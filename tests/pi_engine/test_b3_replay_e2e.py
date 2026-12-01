"""Exercise the exported Python file with a verified, synthetic parquet source."""

import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from easyicu.pi_engine import receipts, tools_data
from easyicu.pi_engine.contracts import EngineConfig, ToolContext
from easyicu.webserver import demo_source_storage as storage
from tests.support.official_demo_raw import official_raw as official_raw
from tests.pi_engine.test_b3_analysis_two_sections import certify_export

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools" / "pi_engine"
PREDICTOR, RESPONSE = "synthetic_predictor", "synthetic_response"
METHOD = "pe_methods_linear"
LOGISTIC = "pe_methods_logistic"
REPLICATE = "pe_replicate_across_dbs"
SANDBOX = "pe_sandbox_run_python"
TOLERANCE = 1e-8


def configure_source(digest, archive_size, scale):
    source = next(source for source in storage.SOURCES if source.database == "eicu_demo")
    storage.SOURCES = (replace(source, size_bytes=archive_size, archive_sha256=digest),)
    concept = SimpleNamespace(
        defined=True, mapped=True, derivation_status=None, derivation_reason_code=None
    )
    tools_data._profile = lambda _: SimpleNamespace(
        database="eicu_demo", schema_database="eicu_demo", concept=lambda _: concept
    )

    def select_stays(_population, database, source):
        key = tools_data.api.get_id_col_for_database(database)
        frame = pd.read_parquet(source / "patient.parquet", columns=[key])
        return frame[key].tolist(), {}

    def load_column(column, _database, source, id_col, _stays):
        frame = pd.read_parquet(source / "patient.parquet", columns=[id_col, column.key])
        if column.key == RESPONSE:
            frame[column.key] *= scale
        return frame, None

    tools_data._select_stays = select_stays
    tools_data._load_column = load_column


def prepare_workspace(root):
    for name in ("code", "tables", "figures", "results", "receipts"):
        (root / name).mkdir(parents=True, exist_ok=True)


def write_fixture_data(official_raw, predictor, response):
    paths, spec, manifest = official_raw
    data = paths.raw / "patient.parquet"
    pd.DataFrame(
        {
            "patientunitstayid": np.arange(predictor.size),
            "uniquepid": [f"synthetic-{index}" for index in range(predictor.size)],
            PREDICTOR: predictor,
            RESPONSE: response,
        }
    ).to_parquet(data, index=False)
    stat = data.stat()
    manifest["tables"][0]["outputs"][0].update(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    (paths.raw / "conversion_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return spec


def configure_extractors(monkeypatch, spec):
    monkeypatch.setattr(tools_data, "_profile", tools_data._profile)
    monkeypatch.setattr(tools_data, "_select_stays", tools_data._select_stays)
    monkeypatch.setattr(tools_data, "_load_column", tools_data._load_column)
    configure_source(spec.archive_sha256, spec.size_bytes, 1)


@pytest.fixture
def replay(official_raw, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    from deliverables_bridge import bridge_deliverables
    from gateway_pi import PiGateway, bound_source

    predictor = np.linspace(-2, 2, 60)
    spec = write_fixture_data(official_raw, predictor, 2 * predictor + np.cos(predictor))
    configure_extractors(monkeypatch, spec)

    run = tmp_path / "run"
    workspace = run / "work"
    prepare_workspace(workspace)
    (run / "private").mkdir(mode=0o700)
    stage = {"db": spec.database, "archive_sha256": spec.archive_sha256}
    source = bound_source(run, stage)
    assert source["format"] == "parquet"
    config = EngineConfig(engine="pi")
    gateway = SimpleNamespace(
        run=run,
        source=source,
        stage=stage,
        config=config,
        allowed_tools={"pe_data_build_table", METHOD},
        call_log=[],
        failed_calls=[],
    )
    build = PiGateway.dispatch_tool(
        gateway,
        "pe_data_build_table",
        {"name": "synthetic", "concepts": [{"key": key} for key in (PREDICTOR, RESPONSE)]},
    )
    assert build.get("status") == "ok", build.get("error_code")
    fit = PiGateway.dispatch_tool(
        gateway,
        METHOD,
        {
            "table_path": "tables/synthetic.parquet",
            "model": {"outcome": RESPONSE, "covariates": [PREDICTOR]},
        },
    )
    assert fit.get("status") == "ok", fit.get("error_code")
    assert fit["data"]["estimates"]

    relative = "code/sandbox-fixture/analysis.py"
    script = workspace / relative
    script.parent.mkdir()
    script.write_text(
        "import os\nimport sys\nfrom pathlib import Path\n"
        "assert Path(__file__).is_file()\n"
        "assert sys.argv == [__file__]\n"
        "assert Path.cwd() == Path(os.environ['EASYICU_SANDBOX_WORKSPACE'])\n"
        "if Path('fail-section-two').exists():\n    raise SystemExit(23)\n"
        "Path('section-two-ran').touch()\n",
        encoding="utf-8",
    )
    script.write_text(
        script.read_text(encoding="utf-8")
        + "\nimport pandas as pd\n"
        + 'count = len(pd.read_parquet("tables/synthetic.parquet"))\n'
        + 'if count == 0: raise SystemExit("Empty synthetic table")\n'
        + 'Path("results/sandbox_row_count.txt").write_text(str(count))\n',
        encoding="utf-8",
    )
    original = subprocess.run(
        [sys.executable, str(script)],
        cwd=workspace,
        env={**os.environ, "EASYICU_SANDBOX_WORKSPACE": str(workspace)},
        capture_output=True,
        timeout=60,
    )
    assert original.returncode == 0
    assert int((workspace / "results/sandbox_row_count.txt").read_text()) > 0
    (workspace / "section-two-ran").unlink()
    (run / "guard.jsonl").write_text(
        json.dumps({"order": 1, "tool": SANDBOX, "status": "ok", "sandbox_script": relative})
        + "\n",
        encoding="utf-8",
    )
    PiGateway.write_replay(gateway, workspace / "code" / "pe_tool_replay.py")
    certify_export(workspace, spec.database)
    bridge_deliverables(run, stage, {})
    ctx = ToolContext("synthetic", "synthetic", workspace, source, config, run / "guard.jsonl")
    return replay_process(tmp_path, spec, ctx)


def replay_process(tmp_path, spec, ctx, *, setup=""):
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "sitecustomize.py").write_text(
        "import os\nimport runpy\nfrom pathlib import Path\n"
        "if guard := os.getenv('RUN_WW3_GUARD'):\n"
        "    runpy.run_path(str(Path(guard) / 'sitecustomize.py'))\n"
        "from tests.pi_engine.test_b3_replay_e2e import configure_source\n"
        "configure_source(os.environ['B3_FIXTURE_DIGEST'], int(os.environ['B3_FIXTURE_SIZE']),\n"
        "                 float(os.environ['B3_FIXTURE_SCALE']))\n" + setup,
        encoding="utf-8",
    )
    return SimpleNamespace(
        path=ctx.workspace / "deliverables" / "analysis.py",
        work=ctx.workspace,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                filter(None, (str(stub), str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH")))
            ),
            "B3_FIXTURE_DIGEST": spec.archive_sha256,
            "B3_FIXTURE_SIZE": str(spec.size_bytes),
            "B3_FIXTURE_SCALE": "1",
        },
        ctx=ctx,
    )


def execute(replay, cwd, *args, **env):
    return subprocess.run(
        [sys.executable, str(replay.path), *map(str, args)],
        cwd=cwd,
        env={**replay.env, **env},
        capture_output=True,
        text=True,
        timeout=60,
    )


def estimates(ctx):
    analyses = receipts.read_analysis(ctx)["analyses"]
    return [row["estimates"][0]["estimate"] for row in analyses if row["tool"] == METHOD]


def estimate_values(ctx):
    return next(
        call["estimates"]
        for call in reversed(receipts.read_analysis(ctx)["analyses"])
        if call["tool"] == METHOD
    )


def check_deviations(recorded, replayed, workspace, *, mismatch):
    try:
        report = json.loads((workspace / "results/replay_deviation.json").read_text(encoding="utf-8"))
        deviations = report["estimates"]
        assert set(report) == {"schema_version", "estimates", "summary", "calls"}
        assert set(deviations) == {row["id"] for row in recorded} and deviations
        for before_row, after_row in zip(recorded, replayed, strict=True):
            estimate_id = before_row["id"]
            before, after = before_row["estimate"], after_row["estimate"]
            difference = abs(before - after)
            assert deviations[estimate_id] == {
                "recorded": before,
                "replayed": after,
                "abs_diff": difference,
                "rel_diff": difference / abs(before),
                "tolerance": TOLERANCE,
                "passed": not mismatch,
            }
        assert report["summary"] == {
            "n_compared": len(deviations),
            "n_failed": len(deviations) if mismatch else 0,
            "ref_remaps": 0 if mismatch else len(deviations),
        }
    except (AssertionError, OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
        pytest.fail(type(error).__name__, pytrace=False)


@pytest.mark.parametrize("mode", ["default", "workspace", "section-two-failure"])
def test_generated_analysis_reproduces_estimates(replay, tmp_path, mode):
    recorded_values = estimate_values(replay.ctx)
    recorded = estimates(replay.ctx)
    assert len(recorded) == 1
    target = replay.work if mode == "default" else tmp_path / "explicit-workspace"
    prepare_workspace(target)
    if mode == "section-two-failure":
        (target / "fail-section-two").touch()
    args = () if mode == "default" else (target,)
    result = execute(replay, tmp_path, *args)
    assert result.returncode == (23 if mode == "section-two-failure" else 0)
    if mode == "section-two-failure":
        assert "Section 2 script failed with exit code 23" in result.stderr
    assert "pe_data_build_table ok" in result.stdout
    assert f"{METHOD} ok" in result.stdout
    actual = estimates(replace(replay.ctx, workspace=target))
    assert len(actual) == (2 if mode == "default" else 1)
    if not math.isclose(actual[-1], recorded[0], abs_tol=TOLERANCE, rel_tol=TOLERANCE):
        pytest.fail("The replayed estimate differs from the recorded estimate")
    assert (target / "section-two-ran").exists() == (mode != "section-two-failure")
    assert not (tmp_path / "section-two-ran").exists()

    check_deviations(
        recorded_values, estimate_values(replace(replay.ctx, workspace=target)),
        target, mismatch=False,
    )


def test_generated_analysis_rebuilds_table_in_fresh_workspace(replay, tmp_path):
    recorded = estimate_values(replay.ctx)
    workspace = tmp_path / "fresh-workspace"
    deliverables = workspace / "deliverables"
    deliverables.mkdir(parents=True)
    exported = deliverables / "analysis.py"
    shutil.copy2(replay.path, exported)
    assert not (workspace / "tables").exists()

    (workspace / "results").mkdir(exist_ok=True)
    (workspace / "results/result_tables.json").write_text("{}", encoding="utf-8")
    result = execute(SimpleNamespace(**{**vars(replay), "path": exported}), tmp_path, workspace)

    assert result.returncode == 0
    assert (workspace / "tables/synthetic.parquet").is_file()
    assert int((workspace / "results/sandbox_row_count.txt").read_text()) > 0
    replayed = estimate_values(replace(replay.ctx, workspace=workspace))
    check_deviations(recorded, replayed, workspace, mismatch=False)


def test_generated_analysis_rejects_bad_binding_and_estimate_drift(replay, tmp_path):
    recorded = estimate_values(replay.ctx)
    unbound = execute(replay, tmp_path, B3_FIXTURE_DIGEST="different-source")
    assert unbound.returncode != 0
    assert "Verified parquet source unavailable" in unbound.stderr

    changed = execute(replay, tmp_path, B3_FIXTURE_SCALE="2")
    assert changed.returncode != 0
    assert f"{METHOD}: replay estimate mismatch" in changed.stderr

    check_deviations(
        recorded, estimate_values(replay.ctx), replay.work, mismatch=True,
    )


def test_finalized_receipt_tool_counts_are_not_builder_evidence(tmp_path):
    prepare_workspace(tmp_path)
    (tmp_path / receipts.RECEIPT_FILE).write_text(
        json.dumps({"tools_called": {"pe_data_build_table": 1}}), encoding="utf-8"
    )
    context = ToolContext(
        "synthetic", "synthetic", tmp_path, {}, EngineConfig(engine="pi"), tmp_path / "guard.jsonl"
    )
    assert receipts.read_builder_definitions(context) == []


@pytest.fixture
def reference_replay(official_raw, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    from deliverables_bridge import bridge_deliverables
    from gateway_pi import PiGateway, bound_source

    predictor = np.repeat([-1.0, 1.0], 30)
    response = np.concatenate([np.arange(30) < events for events in (12, 18)]).astype(int)
    spec = write_fixture_data(official_raw, predictor, response)
    configure_extractors(monkeypatch, spec)

    run = tmp_path / "live"
    stage = {"db": spec.database, "archive_sha256": spec.archive_sha256}
    source = bound_source(run, stage)
    config = EngineConfig(engine="pi")
    builder_args = {"name": "synthetic", "concepts": [{"key": key} for key in (PREDICTOR, RESPONSE)]}
    contexts = []
    for root in (run, tmp_path / "fresh"):
        workspace = root / "work"
        prepare_workspace(workspace)
        private = root / "private"
        private.mkdir(mode=0o700)
        ctx = ToolContext("synthetic", "synthetic", workspace, source, config,
                          workspace / "guard_log.jsonl", private_dir=private)
        built = receipts.dispatch_recorded("pe_data_build_table", builder_args, ctx)
        assert built.get("status") == "ok", built.get("error_code")
        contexts.append(ctx)

    live, fresh = contexts
    gateway = SimpleNamespace(run=run, source=source, stage=stage, config=config,
                              allowed_tools={LOGISTIC, REPLICATE}, call_log=[], failed_calls=[])
    fit = PiGateway.dispatch_tool(gateway, LOGISTIC, {
        "table_path": "tables/synthetic.parquet",
        "model": {"outcome": RESPONSE, "covariates": [PREDICTOR]},
    })
    assert fit.get("status") == "ok", fit.get("error_code")
    live_ref = fit["data"]["estimates"][0]["id"]
    replicated = PiGateway.dispatch_tool(gateway, REPLICATE, {"estimate_ref": live_ref})
    assert replicated.get("status") == "ok", replicated.get("error_code")
    process = replay_process(tmp_path, spec, live, setup=(
        "from easyicu.pi_engine import receipts\n"
        "dispatch_recorded = receipts.dispatch_recorded\n"
        "def observe_reference(tool, arguments, ctx):\n"
        f"    if tool == {REPLICATE!r} and arguments.get('estimate_ref') == os.getenv('B3_UNMAPPED_REF'):\n"
        "        print('Unmapped estimate reference preserved', flush=True)\n"
        "    return dispatch_recorded(tool, arguments, ctx)\n"
        "receipts.dispatch_recorded = observe_reference\n"
    ))

    def run_recipe(**env):
        PiGateway.write_replay(gateway, live.workspace / "code" / "pe_tool_replay.py")
        certify_export(live.workspace, spec.database)
        bridge_deliverables(run, stage, {})
        return execute(process, tmp_path, fresh.workspace, **env)

    def summary():
        path = fresh.workspace / "results/replay_deviation.json"
        return json.loads(path.read_text(encoding="utf-8"))["summary"]

    return SimpleNamespace(calls=gateway.call_log, live_ref=live_ref, run=run_recipe, summary=summary)


def test_generated_analysis_remaps_live_estimate_reference(reference_replay):
    result = reference_replay.run()
    assert result.returncode == 0
    assert f"{REPLICATE} ok " in result.stdout
    assert reference_replay.summary()["ref_remaps"] == 1


def assert_rejects_reference(replay, value):
    replay.calls.append({"tool": REPLICATE, "arguments": {"estimate_ref": value}})
    result = replay.run(B3_UNMAPPED_REF=value)
    assert result.returncode == 1
    assert f"{REPLICATE} ok " in result.stdout
    assert f"{REPLICATE} error not_replicable\n" in result.stdout
    assert "Unmapped estimate reference preserved" in result.stdout


def test_generated_analysis_rejects_unrecorded_estimate_reference(reference_replay):
    live_ref = reference_replay.live_ref
    different_letter = "b" if live_ref[1] == "a" else "a"
    assert_rejects_reference(reference_replay, f"m{different_letter}{live_ref[2:]}")


def test_generated_analysis_rejects_estimate_reference_substring(reference_replay):
    assert_rejects_reference(reference_replay, f"see {reference_replay.live_ref}")


def test_generated_analysis_does_not_map_mismatched_estimate(reference_replay):
    reference_replay.calls[0]["estimates"][0]["label"] = "changed_synthetic_predictor"
    result = reference_replay.run()
    assert result.returncode != 0
    assert f"{LOGISTIC}: replay estimate mismatch" in result.stderr
    assert f"{REPLICATE} error not_replicable\n" in result.stdout
    assert reference_replay.summary().get("ref_remaps") == 0
