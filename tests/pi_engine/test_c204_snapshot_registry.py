"""Offline source-binding checks using disposable synthetic snapshots."""

import hashlib
import json
import os
import sys
from types import SimpleNamespace
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from easyicu.pi_engine import evo, registry, tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.pi_engine.registry import dispatch
from easyicu.pi_engine.workspace import EngineWorkspace
from easyicu.research_agent.canonical_json import canonical_sha256
from tests.support.pi_launch import private_pi_tmp_path as private_pi_tmp_path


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
        (task / "prompt.md").write_text(
            "Analyze the synthetic fixture.", encoding="utf-8"
        )
        _write(task / "task.json", {"seed": 8, "studies": {"fixture": self.study}})
        rc = evo.main(
            [
                "run",
                "--item",
                "fixture",
                "--task-dir",
                str(task),
                "--skills-dir",
                str(skills),
                "--out-dir",
                str(out),
                *(["--stub"] if stub else []),
            ]
        )
        return rc, out

    def assert_refused(self, reason):
        rc, out = self.run()
        assert rc != 0
        assert not (out / "pre.lock").exists()
        assert json.loads((out / "status.json").read_bytes()) == {
            "status": "failed",
            "reason": reason,
        }


@pytest.fixture
def fixture(private_pi_tmp_path, monkeypatch):
    snapshot = private_pi_tmp_path / "private-snapshot"
    snapshot.mkdir()
    parquet = snapshot / "fixture.parquet"
    pd.DataFrame({"synthetic": [True] * 21}).to_parquet(parquet)
    entry = {
        "snapshot_id": "fixture-snapshot",
        "database": "miiv",
        "release": "fixture-release",
        "restriction": "fixture-restriction",
        "role": "evolve",
        "path": str(snapshot),
        "manifest": {parquet.name: hashlib.sha256(parquet.read_bytes()).hexdigest()},
    }
    study = {"snapshot_id": entry["snapshot_id"], "database": "miiv", "check_ids": []}
    built = Fixture(private_pi_tmp_path, entry, study)
    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", str(built.register()))
    monkeypatch.setenv("PI_ENGINE_BASELINE_ROOT", str(private_pi_tmp_path / "baseline"))
    monkeypatch.setenv("TMPDIR", str(private_pi_tmp_path))
    monkeypatch.setattr(evo.launcher(), "run_engine_pi", lambda *_args, **_kwargs: 1)
    return built


@pytest.mark.parametrize(
    ("setting", "reason"),
    [
        ("PI_ENGINE_SNAPSHOT_REGISTRY", "snapshot_registry_unconfigured"),
        ("PI_ENGINE_BASELINE_ROOT", "snapshot_exclusion_unconfigured"),
    ],
    ids=["registry", "exclusion"],
)
@pytest.mark.parametrize("value", [None, "", "   "], ids=["unset", "empty", "blank"])
def test_snapshot_stage_requires_configuration(
    fixture, monkeypatch, setting, reason, value
):
    if value is None:
        monkeypatch.delenv(setting)
    else:
        monkeypatch.setenv(setting, value)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: fixture.root / "home"))

    def unexpected_open(*args):
        pytest.fail("unconfigured binding must refuse before opening any directory")

    monkeypatch.setattr(tools_data, "SecureDirectory", unexpected_open)
    attempt = fixture.root / "attempt"
    with pytest.raises(tools_data.Refused, match=f"^{reason}$"):
        evo.stage_study(
            attempt,
            "fixture",
            fixture.root / "task",
            evo.Study.model_validate(fixture.study),
            fixture.root / "skills",
            stub=False,
        )
    assert not attempt.exists()


def test_snapshot_explicit_paths_override_environment(fixture, monkeypatch):
    monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", "unusable")
    monkeypatch.setenv("PI_ENGINE_BASELINE_ROOT", str(fixture.root))
    args = (fixture.entry["snapshot_id"], "miiv")
    config = dict(registry=fixture.register(), baseline_root=fixture.root / "baseline")
    assert tools_data.bind_snapshot(*args, **config).model_dump() == fixture.entry

    fixture.entry["path"] = str(config["baseline_root"] / "sealed_ref_fixture")
    fixture.register()
    with pytest.raises(tools_data.Refused, match="^snapshot_sealed_path_refused$"):
        tools_data.bind_snapshot(*args, **config)


@pytest.mark.parametrize(
    ("root", "sealed"),
    [
        pytest.param("baseline", True, id="relative"),
        pytest.param("./baseline", True, id="dot-slash-relative"),
        pytest.param(" {baseline}", True, id="leading-space"),
        pytest.param("{baseline} ", True, id="trailing-space"),
        pytest.param("{baseline}/../other", True, id="nonterminal-parent-other"),
        pytest.param("{baseline}/../baseline", True, id="nonterminal-parent-self"),
        pytest.param("baseline", False, id="relative-ordinary-snapshot"),
        pytest.param("baseline/..", True, id="relative-terminal-parent"),
        pytest.param("{baseline}/..", True, id="absolute-terminal-parent"),
        pytest.param("bad\x00root", True, id="relative-nul"),
        pytest.param("{baseline}\x00root", True, id="absolute-nul"),
        pytest.param("{baseline}\nroot", True, id="internal-newline"),
        pytest.param("{baseline}\x7froot", True, id="internal-del"),
        pytest.param("{baseline}\x85root", True, id="internal-c1"),
    ],
)
def test_snapshot_malformed_exclusion_root_refused(fixture, monkeypatch, root, sealed):
    baseline = fixture.root / "baseline"
    baseline.mkdir()
    if sealed:
        snapshot = Path(fixture.entry["path"]).rename(baseline / "sealed_ref_probe")
        fixture.entry["path"] = str(snapshot)
    registry_path = fixture.register()
    elsewhere = fixture.root / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    with monkeypatch.context() as patch:
        accessed = _observe_io(patch)
        with pytest.raises(tools_data.Refused, match="^snapshot_exclusion_invalid$"):
            tools_data.bind_snapshot(
                "fixture-snapshot",
                "miiv",
                registry=registry_path,
                baseline_root=root.format(baseline=baseline),
            )
        assert not accessed


def test_snapshot_exclusion_root_allows_internal_spaces_and_dots(fixture):
    entry = tools_data.bind_snapshot(
        "fixture-snapshot", "miiv", baseline_root=fixture.root / "baseline .. archive"
    )
    assert entry.model_dump() == fixture.entry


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
    fixture.assert_refused("role_not_allowed")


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
        workspace.create_run(
            "synthetic", "synthetic", {"binding": "evaluator_snapshot"}, EngineConfig()
        )
    assert not list(tmp_path.iterdir())


def test_evolve_binds_builds_rounded_aggregates_and_records_identity(
    fixture, monkeypatch
):
    launch = evo.launcher()
    entry = fixture.entry
    snapshot = Path(entry["path"])
    monkeypatch.setattr(tools_data, "verified_public_demo_raw", lambda _path: None)

    def select(_population, _database, source):
        assert source == snapshot
        frame = pd.read_parquet(source / "fixture.parquet")
        return frame.index.tolist(), {
            "synthetic_step": {"n": len(frame), "excluded": 3}
        }

    def load(column, _database, _source, id_col, stays):
        return pd.DataFrame({id_col: stays, column.key: True}), None

    monkeypatch.setattr(tools_data, "_select_stays", select)
    monkeypatch.setattr(tools_data, "_load_column", load)

    def run(_item, attempt, *, source_override, **_kwargs):
        assert source_override["binding"] == "evaluator_snapshot"
        assert source_override["snapshot_id"] == entry["snapshot_id"]
        (attempt / "private").mkdir()
        ctx = ToolContext(
            "synthetic",
            "synthetic",
            attempt / "work",
            {**source_override, "database": "mimic_iv"},
            EngineConfig(engine="pi"),
            attempt / "guard.jsonl",
            private_dir=attempt / "private",
        )
        result = dispatch(
            "pe_data_build_table", {"name": "fixture_table", "outcomes": ["death"]}, ctx
        )
        assert result["status"] == "ok", result.get("error_code")
        assert result["data"]["n_rows"] == 20
        assert result["data"]["cohort_flow"]["synthetic_step"]["excluded"] == "<10"
        assert str(snapshot) not in json.dumps(result)
        for rel in ("PROMPT.md", "stage.json"):
            assert str(snapshot) not in (attempt / rel).read_text(encoding="utf-8")
        parquet = snapshot / "fixture.parquet"
        original = parquet.read_bytes()
        parquet.write_bytes(original + b"\x00")
        denied = dispatch(
            "pe_data_build_table", {"name": "changed_table", "outcomes": ["death"]}, ctx
        )
        assert denied["status"] == "error" and denied["files"] == []
        parquet.write_bytes(original)
        for role in ("held_out", "dev"):
            entry["role"] = role
            fixture.register()
            ctx.source["registry_entry_sha256"] = canonical_sha256(entry)
            denied = dispatch(
                "pe_data_build_table",
                {"name": "denied_table", "outcomes": ["death"]},
                ctx,
            )
            assert denied["status"] == "error"
            assert denied["files"] == []
        launch.write_run_receipt(
            attempt, {"engine_identity": launch.engine_identity(source=source_override)}
        )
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
        "kind": "evaluator_snapshot",
        "snapshot_id": entry["snapshot_id"],
        "release": entry["release"],
    }
    assert str(snapshot) not in json.dumps(receipt)


def test_agent_cannot_change_source_binding(fixture, monkeypatch):
    def demo_lookup(_path):
        pytest.fail("An evaluator binding may only be checked against the registry.")

    monkeypatch.setattr(tools_data, "verified_public_demo_raw", demo_lookup)
    ctx = ToolContext(
        "synthetic",
        "synthetic",
        fixture.root,
        {
            "database": "miiv",
            "path": fixture.entry["path"],
            "binding": "evaluator_snapshot",
            "snapshot_id": "unregistered",
        },
        EngineConfig(engine="pi"),
        fixture.root / "guard.jsonl",
    )
    params = {"name": "fixture_table", "outcomes": ["death"]}
    forged = dispatch(
        "pe_data_build_table",
        {
            **params,
            "binding": "evaluator_snapshot",
            "snapshot_id": fixture.entry["snapshot_id"],
            "path": fixture.entry["path"],
        },
        ctx,
    )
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


def _observe_io(monkeypatch):
    paths = []

    def observe(operation):
        def record(path, *args, **kwargs):
            # The offline test runner instruments operations independently of the binder.
            frame = sys._getframe(1)
            while frame and frame.f_globals.get("__name__") != tools_data.__name__:
                if frame.f_globals.get("__name__") == "sitecustomize":
                    return operation(path, *args, **kwargs)
                frame = frame.f_back
            if frame and not isinstance(path, int):
                path_text = os.fsdecode(path)
                if (fd := kwargs.get("dir_fd")) is not None:
                    path_text = os.path.join(
                        os.readlink(f"/proc/self/fd/{fd}"), path_text
                    )
                paths.append(Path(os.path.abspath(path_text)))
            return operation(path, *args, **kwargs)

        return record

    for name in ("lstat", "stat", "open", "listdir", "scandir", "access"):
        monkeypatch.setattr(os, name, observe(getattr(os, name)))
    for module in (__import__("builtins"), __import__("io")):
        monkeypatch.setattr(module, "open", observe(module.open))
    monkeypatch.setattr(os.path, "realpath", observe(os.path.realpath))
    return paths


@pytest.mark.parametrize(
    "case",
    [
        "sibling",
        "duplicate-key",
        "equal",
        "evolve-nested",
        "held-out-nested",
        "relative",
        "nul",
        "dotdot",
        "duplicate-id",
        "registry-parent",
        "registry-relative",
        "registry-dotdot",
        "registry-owner",
        "registry-mode",
        "registry-dict",
        "excluded-link",
        "sealed-ref",
        "build-ref",
        "baseline",
        "baseline-ancestor",
        "sealed-link",
        "other-ref",
    ],
)
def test_registry_checks_do_not_touch_protected_paths(fixture, monkeypatch, case):
    registry_path = fixture.root / "snapshots.json"
    source = Path(fixture.entry["path"])
    baseline = fixture.root / "baseline"
    sealed = baseline / "sealed_ref_x"
    sealed.mkdir(parents=True)
    held = source.with_name(source.name + "-held-out")
    held_entry = {
        **fixture.entry,
        "role": "held_out",
        "snapshot_id": "other",
        "path": str(held),
    }
    excluded = (fixture.root / "uncreated-attempt",)
    expected = "snapshot_registry_invalid"

    if case == "duplicate-key":
        payload = json.dumps([fixture.entry, held_entry])
        registry_path.write_text(
            payload.replace('"role": "evolve"', '"role":"held_out","role":"evolve"')
        )
    elif case in {
        "registry-parent",
        "registry-relative",
        "registry-dotdot",
        "registry-owner",
        "registry-mode",
        "registry-dict",
    }:
        if case == "registry-parent":
            parent = fixture.root / "symlink-parent"
            parent.symlink_to(fixture.root, target_is_directory=True)
            monkeypatch.setenv(
                "PI_ENGINE_SNAPSHOT_REGISTRY", str(parent / registry_path.name)
            )
        elif case == "registry-relative":
            monkeypatch.chdir(fixture.root)
            monkeypatch.setenv("PI_ENGINE_SNAPSHOT_REGISTRY", registry_path.name)
        elif case == "registry-dotdot":
            monkeypatch.setenv(
                "PI_ENGINE_SNAPSHOT_REGISTRY", str(source / ".." / registry_path.name)
            )
        elif case == "registry-owner":
            owner = os.getuid()
            monkeypatch.setattr(os, "getuid", lambda: owner + 1)
        elif case == "registry-mode":
            registry_path.chmod(0o644)
        else:
            _write(registry_path, fixture.entry)
    else:
        if case in {"sibling", "other-ref"}:
            if case == "other-ref":
                source = source.rename(baseline.with_name("other_ref"))
                fixture.entry["path"] = str(source)
            expected = None
        elif case == "equal":
            held = source
        elif case == "evolve-nested":
            nested = held / "nested"
            held.mkdir()
            fixture.entry["path"] = str(source.rename(nested))
        elif case == "held-out-nested":
            held = source / "nested"
        elif case in {"relative", "nul"}:
            # A malformed entry invalidates the registry even when it was not selected.
            held_entry["path"] = str(held) + "\x00" if case == "nul" else "relative"
        elif case == "dotdot":
            held_entry["path"] = str(source / ".." / held.name)
        elif case == "duplicate-id":
            held_entry["snapshot_id"] = fixture.entry["snapshot_id"]
        elif case == "excluded-link":
            alias = source.with_name("excluded")
            alias.symlink_to(source, target_is_directory=True)
            excluded += (alias,)
            expected = "snapshot_path_refused"
        elif case == "sealed-link":
            alias = source.with_name("sealed-alias")
            alias.symlink_to(sealed, target_is_directory=True)
            fixture.entry["path"] = str(alias)
            expected = "snapshot_path_refused"
        else:
            fixture.entry["path"] = str(
                {
                    "sealed-ref": sealed / "nested",
                    "build-ref": baseline / "build_ref_y",
                    "baseline": baseline,
                    "baseline-ancestor": baseline.parent,
                }[case]
            )
            expected = "snapshot_sealed_path_refused"
        if case not in {"relative", "dotdot", "nul"}:
            held_entry["path"] = str(held)
        entries = (
            [fixture.entry]
            if case == "baseline-ancestor"
            else [fixture.entry, held_entry]
        )
        _write(registry_path, entries)

    with monkeypatch.context() as patch:
        accessed = _observe_io(patch)
        try:
            if expected is None:
                assert (
                    tools_data.bind_snapshot(
                        fixture.entry["snapshot_id"], "miiv", excluded=excluded
                    ).model_dump()
                    == fixture.entry
                )
            else:
                with pytest.raises(tools_data.Refused, match=f"^{expected}$"):
                    tools_data.bind_snapshot(
                        fixture.entry["snapshot_id"], "miiv", excluded=excluded
                    )
        finally:
            assert not any(
                p.is_relative_to(held) or p.is_relative_to(baseline) for p in accessed
            )
        accessed.clear()
        exec("open(p).close()", {"__name__": tools_data.__name__, "p": registry_path})
        assert registry_path in accessed


def test_hosted_service_refuses_evaluator_binding(tmp_path):
    from easyicu.webserver.pi_copilot.service import PiCopilotError, PiCopilotService

    source = {
        "binding": "evaluator_snapshot",
        "path": str(tmp_path / "snapshot"),
        "database": "miiv",
    }
    service = SimpleNamespace(
        workspace_root=tmp_path,
        _bound_study_context=lambda _record: {"data_source": source},
    )
    record = SimpleNamespace(
        project_id="synthetic",
        binding=SimpleNamespace(study_context_id="synthetic"),
        data_source_authorization=SimpleNamespace(status="confirmed"),
        session_id="synthetic",
    )
    with pytest.raises(PiCopilotError) as exc:
        PiCopilotService._start_engine_run(
            service, record, "synthetic", EngineConfig(engine="pi"), {}
        )
    assert exc.value.code == "evaluator_snapshot_hosted_refused"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", ["missing", "symlink"])
def test_model_run_requires_regular_run_receipt(fixture, monkeypatch, kind):
    def run(_item, attempt, **_kwargs):
        deliverables = attempt / "work/deliverables"
        deliverables.mkdir(exist_ok=True)
        (deliverables / "analysis.py").write_text("# Synthetic fixture.\n")
        if kind == "symlink":
            receipt = attempt / "work/receipts/run_receipt.json"
            receipt.parent.mkdir(exist_ok=True)
            target = receipt.with_suffix(".target")
            target.write_text("{}")
            receipt.symlink_to(target)
        return 0

    monkeypatch.setattr(evo.launcher(), "run_engine_pi", run)
    rc, out = fixture.run()
    assert rc != 0
    assert json.loads((out / "status.json").read_bytes()) == {
        "status": "failed",
        "reason": "run_receipt_missing",
    }
    assert not (out / "post.lock").exists()
    assert not (out / "run_receipt.json").exists()


def test_non_stub_catalog_ceiling_precedes_write(tmp_path, monkeypatch):
    launch = evo.launcher()
    monkeypatch.setattr(
        registry,
        "catalog",
        lambda _config: [{"name": "synthetic", "description": "é" * 60_000}],
    )
    with pytest.raises(
        launch.import_s2432("launch").LaunchError, match="^tool_catalog_too_large$"
    ):
        launch.prepare_pi_config_bundle(tmp_path, EngineConfig(engine="pi"))
    assert not (tmp_path / "pi_config/tool_catalog.json").exists()


def test_real_launch_records_evaluator_binding_with_oversized_stub_catalog(
    private_pi_tmp_path, monkeypatch
):
    launch = evo.launcher()
    task, skills, attempt = (
        private_pi_tmp_path / name for name in ("task", "skills", "attempt")
    )
    task.mkdir()
    (skills / "rules").mkdir(parents=True)
    (task / "prompt.md").write_text("Analyze the synthetic fixture.")
    study = evo.StubStudy(snapshot_id="synthetic", database="miiv", check_ids=[])
    source = evo.stage_study(attempt, "synthetic", task, study, skills, stub=True)
    source.update(binding="evaluator_snapshot", snapshot_id=study.snapshot_id)
    real_catalog = registry.catalog

    def oversized(config):
        entries = list(real_catalog(config))
        entries[0] = {
            **entries[0],
            "description": entries[0]["description"] + " " * 120_001,
        }
        return entries

    monkeypatch.setattr(registry, "catalog", oversized)
    affinity = os.sched_getaffinity(0)
    try:
        assert (
            launch.run_engine_pi(
                "synthetic",
                attempt,
                stub=True,
                skip_collect=True,
                source_override=source,
            )
            == 0
        )
    finally:
        os.sched_setaffinity(0, affinity)
    receipt = json.loads((attempt / "work/receipts/run_receipt.json").read_bytes())
    assert receipt["engine_identity"]["source_binding"] == {
        "kind": "evaluator_snapshot",
        "snapshot_id": "synthetic",
    }
    assert (attempt / "pi_config/tool_catalog.json").stat().st_size > 120_000


@pytest.mark.parametrize(
    "module,name",
    [("os", "scandir"), ("os", "access"), ("builtins", "open"), ("io", "open")],
)
def test_observer_records_additional_io(monkeypatch, tmp_path, module, name):
    path = tmp_path if name in {"scandir", "access"} else tmp_path / "synthetic"
    if path != tmp_path:
        path.write_text("synthetic")
    with monkeypatch.context() as patch:
        paths = _observe_io(patch)
        operation = getattr(__import__(module), name)
        args = (path, os.F_OK) if name == "access" else (path,)
        namespace = {
            "__name__": tools_data.__name__,
            "operation": operation,
            "args": args,
        }
        exec("result = operation(*args)", namespace)
        if hasattr(namespace["result"], "close"):
            namespace["result"].close()
        assert path in paths
