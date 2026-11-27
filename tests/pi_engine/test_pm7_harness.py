"""Tests for the trimmed PM7 engine=pi run harness."""

from __future__ import annotations

from tests.support.node import run_node

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import types

from pydantic import BaseModel, ConfigDict, Field, ValidationError
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_PI_DIR = REPO_ROOT / "tools/pi_engine"
if str(TOOLS_PI_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_PI_DIR))

from easyicu.pi_engine import sandbox as pi_sandbox  # noqa: E402
from easyicu.pi_engine.contracts import (  # noqa: E402
    Definition,
    EngineConfig,
    Estimate,
    FlowStep,
    ResultsDocument,
    ToolContext,
    ToolResult,
    ToolSpec,
)
from easyicu.pi_engine.guard import guard_output, log_guard  # noqa: E402
import deliverables_bridge  # noqa: E402
import gateway_pi  # noqa: E402
import launch_pi  # noqa: E402
import sandbox_pi  # noqa: E402
import stage_pi  # noqa: E402
import stub_model_pi  # noqa: E402
from test_m1c_results import install_complete_stub_manuscript


# ---------------------------------------------------------------------------
# Test-only fake easyicu.pi_engine.registry (follows frozen INTERFACES.md)
# ---------------------------------------------------------------------------


class _DescribeParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    include_docs: bool = True


class _WriteResultsParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(default="Synthetic Aggregate Dry Run", max_length=200)
    analysis_n: int = Field(default=30, ge=10, le=100000)


class _ValidateParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _compile_tiny_pdf(work: Path, title: str, n_val: int) -> None:
    tmp_dir = work / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tex = tmp_dir / "manuscript.tex"
    tex.write_text(
        f"\\documentclass{{article}}\\pagestyle{{empty}}\\begin{{document}}{title}. Cohort n = {n_val}.\\end{{document}}\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["pdflatex", "-halt-on-error", "-interaction=batchmode", f"-output-directory={tmp_dir}", str(tex)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    (work / "manuscript").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(tmp_dir / "manuscript.pdf", work / "manuscript/manuscript.pdf")


def _run_fake_data_describe(params: _DescribeParams, ctx: ToolContext) -> ToolResult:
    source_path = Path(str(ctx.source.get("path", "")))
    table_count = sum(1 for _ in source_path.rglob("*.csv*")) if source_path.is_dir() else 0
    return ToolResult(
        status="ok",
        summary="Staged demo source ready.",
        data={"database": str(ctx.source.get("database", "miiv")), "table_file_count": table_count},
        files=[],
    )


def _run_fake_results_write(params: _WriteResultsParams, ctx: ToolContext) -> ToolResult:
    ws = ctx.workspace
    for sub in ("results", "manuscript", "code", "tmp"):
        (ws / sub).mkdir(parents=True, exist_ok=True)
    n_val = (params.analysis_n // 10) * 10
    doc = ResultsDocument(
        question="Synthetic offline dry-run question placeholder.",
        database=str(ctx.source.get("database", "miiv")),
        cohort_flow=[FlowStep(step="eligible", n=n_val + 10), FlowStep(step="analysis", n=n_val, excluded=10, reason="synthetic")],
        definitions=[
            Definition(role="population", key="age"),
            Definition(role="exposure", key="lact"),
            Definition(role="outcome", key="death"),
        ],
        estimates=[
            Estimate(
                id="primary", label="Synthetic RR", measure="RR", estimate=1.2,
                ci_low=0.95, ci_high=1.5, p_value=0.12, n=n_val, events=10, method="synthetic_stub",
            )
        ],
        limitations=["Offline stub dry run; no clinical data analyzed."],
    )
    (ws / "results/result_tables.json").write_text(json.dumps(doc.model_dump(), indent=2) + "\n", encoding="utf-8")
    (ws / "code/analysis.py").write_text("def main():\n    return 30\n", encoding="utf-8")
    (ws / "manuscript/references.bib").write_text(
        "@article{synth2026, author={Test}, title={Synthetic Aggregate Dry Run}, year={2026}}\n",
        encoding="utf-8",
    )
    _compile_tiny_pdf(ws, params.title, n_val)
    return ToolResult(
        status="ok",
        summary="Synthetic results and manuscript written.",
        data={"n": n_val},
        files=["results/result_tables.json", "manuscript/manuscript.pdf", "manuscript/references.bib", "code/analysis.py"],
    )


def _run_fake_validate(_params: _ValidateParams, ctx: ToolContext) -> ToolResult:
    ok = (ctx.workspace / "results/result_tables.json").is_file()
    return ToolResult(status="ok" if ok else "error", summary="Validation complete.", data={"valid": ok}, files=[])


def make_fake_registry() -> types.ModuleType:
    """Build a test-only fake easyicu.pi_engine.registry matching INTERFACES.md."""
    specs = (
        ToolSpec(name="pe_data_describe", group="data", description="Describe staged demo source.", params=_DescribeParams, run=_run_fake_data_describe),
        ToolSpec(name="pe_results_write", group="results", description="Write synthetic results and manuscript.", params=_WriteResultsParams, run=_run_fake_results_write, mutating=True),
        ToolSpec(name="pe_validators_check", group="validators", description="Validate workspace artifacts.", params=_ValidateParams, run=_run_fake_validate),
        *pi_sandbox.TOOLS,
    )

    def all_tools(config: EngineConfig) -> list[ToolSpec]:
        disabled_groups = set(config.disabled_tool_groups)
        if config.raw_tables_mode:
            disabled_groups.add("concepts")
        disabled_names = set(config.disabled_tools)
        return [s for s in specs if s.group not in disabled_groups and s.name not in disabled_names]

    def catalog(config: EngineConfig) -> list[dict]:
        return [
            {"name": s.name, "group": s.group, "description": s.description, "parameters": s.params.model_json_schema()}
            for s in all_tools(config)
        ]

    def dispatch(name: str, args: dict, ctx: ToolContext) -> dict:
        enabled = {s.name: s for s in all_tools(ctx.config)}
        spec = enabled.get(name)
        if spec is None:
            raw = {"status": "error", "error_code": "unknown_tool", "summary": "Tool is not enabled.", "data": {}, "files": []}
        else:
            try:
                parsed = spec.params.model_validate(args)
                raw = spec.run(parsed, ctx).model_dump()
            except ValidationError:
                raw = {"status": "error", "error_code": "invalid_params", "summary": "Invalid parameters.", "data": {}, "files": []}
        guarded, status = guard_output(raw, ctx)
        log_guard(ctx, name, status)
        return {**guarded, "guard": status}

    mod = types.ModuleType("easyicu.pi_engine.registry")
    mod.all_tools = all_tools
    mod.catalog = catalog
    mod.dispatch = dispatch
    return mod


def _make_subprocess_stub_python(tmp_dir: Path, use_fake_registry: bool) -> Path:
    """Create a test-only Python wrapper that injects the fake registry into subprocesses."""
    driver = tmp_dir / "_inject_fake_registry.py"
    driver.write_text(
        "import runpy, sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT / 'tests/pi_engine')!r})\n"
        "import test_pm7_harness as _h\n"
        "_h.install_complete_stub_manuscript()\n"
        f"if {use_fake_registry!r}: sys.modules['easyicu.pi_engine.registry'] = _h.make_fake_registry()\n"
        "script = sys.argv[1]\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(script, run_name='__main__')\n",
        encoding="utf-8",
    )
    wrapper = tmp_dir / "python_with_fake_registry.sh"
    real_py = os.environ.get("PI_ENGINE_PYTHON", sys.executable)
    wrapper.write_text(
        f'#!/usr/bin/env bash\nshift\nexec "{real_py}" -B "{driver}" "$@"\n',
        encoding="utf-8",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    return wrapper


@pytest.fixture
def private_scratch():
    base = REPO_ROOT / ".pm7_pytest_scratch"
    base.mkdir(mode=0o700, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="run-", dir=str(base)))
    try:
        yield scratch
    finally:
        for path in sorted(scratch.rglob("*"), reverse=True):
            try:
                path.chmod(0o700 if path.is_dir() else 0o600)
            except OSError:
                pass
        try:
            scratch.chmod(0o700)
        except OSError:
            pass
        shutil.rmtree(scratch, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_no_stub_registry_in_production_code(monkeypatch, private_scratch: Path):
    assert not (TOOLS_PI_DIR / "registry_bridge.py").exists()
    assert not (TOOLS_PI_DIR / "tool_worker.py").exists()
    for py_file in TOOLS_PI_DIR.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        names = {getattr(n, "name", None) or getattr(n, "id", None) for n in ast.walk(tree)}
        assert "STUB_TOOLS" not in names
        assert "_discover_landed_tools" not in names
        assert "registry_bridge" not in names
    monkeypatch.setitem(sys.modules, "easyicu.pi_engine.registry", None)
    run_dir = private_scratch / "pi-missing-reg"
    run_dir.mkdir()
    with pytest.raises(ModuleNotFoundError):
        launch_pi.prepare_pi_config_bundle(run_dir, EngineConfig(engine="pi"))


def test_staging_synthetic_and_verify(private_scratch: Path):
    meter_mod = sandbox_pi.import_s2432("meter")
    run_dir = private_scratch / "pi-DE1-stage"
    meta = stage_pi.stage_synthetic_run("DE1", 1, run_dir, arm="pi_custom", scratch_parent=private_scratch)
    assert meta["arm"] == "pi_custom"
    assert meta["engine"] == "pi"
    assert meta["qid"] == "DE1"
    assert meta["literature_staged"] is True
    assert not (run_dir / "skills/sitecustomize.py").exists()
    for sub in ("tables", "results", "figures", "manuscript", "code", "receipts", "deliverables"):
        assert (run_dir / "work" / sub).is_dir()
    meter_mod.verify_stage(run_dir, meta)
    with pytest.raises(ValueError):
        stage_pi.stage_pi_run("DE1", 1, Path("/tmp/pm7-forbidden-root"))


@pytest.mark.parametrize("expose", [False, True], ids=["isolated", "mounted_sentinel"])
def test_leak_self_test_probe(expose: bool, tmp_path: Path):
    sentinel = tmp_path / "fixture"
    sentinel.mkdir()
    hidden = "/home/pm7-fixture/sealed_ref_synthetic"
    cmd = sandbox_pi.base()
    if expose:
        cmd.extend(("--ro-bind", str(sentinel), hidden))
    assert sandbox_pi.leak_probe(cmd, [hidden]) is (not expose)


def test_leak_self_test_on_agent_and_pm5_compute_sandbox(private_scratch: Path):
    run_dir = private_scratch / "pi-DE1-mounts"
    stage = stage_pi.stage_synthetic_run("DE1", 1, run_dir, scratch_parent=private_scratch)
    for name in ("runtime", "bridge", "pi_config", "pi_config/pi_skills"):
        (run_dir / name).mkdir(mode=0o700, exist_ok=True)
    prompt_file = run_dir / "pi_config/system_prompt.md"
    catalog_file = run_dir / "pi_config/tool_catalog.json"
    prompt_file.write_text("Synthetic system prompt\n", encoding="utf-8")
    catalog_file.write_text("[]\n", encoding="utf-8")
    agent_cmd = sandbox_pi.agent_command(
        run_dir, run_dir / "bridge", sandbox_pi.node_binary(), sandbox_pi.pi_node_modules(),
        system_prompt_file=prompt_file, tool_catalog_file=catalog_file, pi_skills_dir=run_dir / "pi_config/pi_skills",
    )
    assert sandbox_pi.leak_probe(agent_cmd[: agent_cmd.index("--")], sandbox_pi.target_paths()) is True
    assert sandbox_pi.compute_leak_probe(run_dir, stage, EngineConfig(engine="pi")) is True
    # Exercise PM5 compute sandbox directly
    ctx = ToolContext(
        session_id="s", run_id="r", workspace=run_dir / "work",
        source={"database": "miiv", "path": str(run_dir / "data" / stage["raw_directory"])},
        config=EngineConfig(engine="pi"), guard_log=run_dir / "work/guard_log.jsonl",
    )
    spec = pi_sandbox.TOOLS[0]
    res = spec.run(spec.params.model_validate({"code": "import json\nprint(json.dumps({'aggregates': {'g': {'n': 20}}}))\n"}), ctx)
    assert res.status == "ok"
    assert res.data["aggregates"]["g"]["n"] == 20


def test_registry_toggles_and_guard(monkeypatch, private_scratch: Path):
    fake_reg = make_fake_registry()
    monkeypatch.setitem(sys.modules, "easyicu.pi_engine.registry", fake_reg)
    run_dir = private_scratch / "pi-toggles"
    stage = stage_pi.stage_synthetic_run("DE1", 1, run_dir, scratch_parent=private_scratch)
    (run_dir / "skills/pi_skills").chmod(0o700)
    (run_dir / "skills/pi_skills/skip_me.md").write_text("# Skip\n", encoding="utf-8")
    cfg = EngineConfig(
        engine="pi",
        disabled_tool_groups=("validators",),
        disabled_tools=("pe_sandbox_run_python",),
        disabled_skills=("skip_me",),
        raw_tables_mode=True,
    )
    _, catalog_path, skills_dir, entries = launch_pi.prepare_pi_config_bundle(run_dir, cfg)
    names = {e["name"] for e in entries}
    assert "pe_validators_check" not in names
    assert "pe_sandbox_run_python" not in names
    assert "pe_data_describe" in names
    assert json.loads(catalog_path.read_text(encoding="utf-8")) == entries
    assert not (skills_dir / "skip_me.md").exists()

    # Verify gateway dispatch respects toggles and logs guard decisions
    gw = object.__new__(gateway_pi.PiGateway)
    gw.run, gw.stage, gw.config, gw.allowed_tools = run_dir.resolve(), stage, cfg, names
    ok = gw.dispatch_tool("pe_data_describe", {"include_docs": False})
    assert ok["status"] == "ok"
    assert ok["guard"] in ("passed", "redacted", "blocked")
    blocked = gw.dispatch_tool("pe_validators_check", {})
    assert blocked["status"] == "error"
    assert blocked["error_code"] == "invalid_tool_request"
    bad_params = gw.dispatch_tool("pe_data_describe", {"unexpected_field": 1})
    assert bad_params["status"] == "error"
    lines = (run_dir / "work/guard_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


_DELIVS = ("manuscript.pdf", "references.bib", "result_tables.json")


def _certify(work: Path, skip: str = "", bad: str = "") -> None:
    files = []
    for rel in ("manuscript/manuscript.pdf", "manuscript/references.bib", "deliverables/result_tables.json"):
        if not (skip and rel.endswith(skip)):
            sha = hashlib.sha256((work / rel).read_bytes()).hexdigest()
            if bad and rel.endswith(bad):
                sha = "0" * 64
            files.append({"path": rel, "sha256": sha})
    (work / "receipts/deliverables.json").write_text(json.dumps({"files": files}))


@pytest.mark.parametrize(
    "mode,skip,bad,blocked",
    [
        ("mismatch", "", "manuscript.pdf", ("manuscript.pdf",)),
        ("no_receipt", "", "", _DELIVS),
        ("missing_entry", "manuscript.pdf", "", ("manuscript.pdf",)),
        ("uncertified_res", "result_tables.json", "", ("result_tables.json",)),
        ("certified", "", "", ()),
    ],
)
def test_bridge_verifies_export_receipt(tmp_path: Path, mode, skip, bad, blocked):
    work = tmp_path / "work"
    for sub in ("manuscript", "results", "receipts", "deliverables"):
        (work / sub).mkdir(parents=True)
    (work / "manuscript/manuscript.pdf").write_bytes(b"%PDF-1.4 synthetic\n")
    (work / "manuscript/references.bib").write_text("@article{s,year={2026}}\n")
    raw = '{"cohort_flow":[{"step":"a","n":30}]}'
    (work / "results/result_tables.json").write_text(raw)
    if mode not in ("no_receipt", "uncertified_res"):
        (work / "deliverables/result_tables.json").write_text(raw)
    if mode != "no_receipt":
        _certify(work, skip=skip, bad=bad)
    res = deliverables_bridge.bridge_deliverables(tmp_path, {}, {})
    for name in blocked:
        assert res[name] is False and not (work / "deliverables" / name).exists()
        assert res["withheld"][name] == "deliverable_unverified"
    log = (work / "deliverables/run.log").read_text()
    assert ("next_action" in res) is ("withheld=" in log) is bool(blocked)
    if not blocked:
        assert all(res.values()) and "withheld" not in res
        rounds = stub_model_pi.build_rounds({"pe_results_record", "pe_export_package"})
        assert rounds[-1] == ("pe_export_package", {})


def test_deliverables_bridge_layout_and_s2432_collector(private_scratch: Path):
    collect_mod = sandbox_pi.import_s2432("collect")
    run_dir = private_scratch / "pi-DE1-bridge"
    stage = stage_pi.stage_synthetic_run("DE1", 1, run_dir, scratch_parent=private_scratch)
    work = run_dir / "work"
    doc = ResultsDocument(
        question="Synthetic bridge test", database="miiv",
        cohort_flow=[FlowStep(step="eligible", n=40), FlowStep(step="analysis", n=30, excluded=10)],
        definitions=[Definition(role="population", key="age"), Definition(role="outcome", key="death")],
        estimates=[Estimate(id="primary", label="Primary RR", measure="RR", estimate=1.15, ci_low=0.9, ci_high=1.45, n=30, events=10, method="synthetic")],
    )
    (work / "results/result_tables.json").write_text(json.dumps(doc.model_dump(), indent=2), encoding="utf-8")
    # Multiple scripts in code/ must concatenate in run order with # --- <file> --- headers
    s1 = work / "code/01_cohort.py"
    s2_dir = work / "code/sandbox-0001"
    s2_dir.mkdir(parents=True)
    s2 = s2_dir / "analysis.py"
    s1.write_text("COHORT_N = 30\n", encoding="utf-8")
    s2.write_text("def main():\n    return COHORT_N\n", encoding="utf-8")
    os.utime(s1, (1000, 1000))
    os.utime(s2, (2000, 2000))
    # Table data must never be copied into deliverables/
    (work / "tables/private_cohort.parquet").write_bytes(b"PAR1")
    (work / "manuscript/references.bib").write_text("@article{synth2026, author={Test}, title={Synthetic}, year={2026}}\n", encoding="utf-8")
    _compile_tiny_pdf(work, "Synthetic bridge", 30)
    proj = deliverables_bridge.project_results_document(doc.model_dump())
    (work / "deliverables/result_tables.json").write_text(json.dumps(proj))
    _certify(work)
    (run_dir / "events.jsonl").write_text('{"type":"task.started"}\n', encoding="utf-8")
    (run_dir / "codex.stderr.log").write_text("", encoding="utf-8")
    receipt = {"model": "gpt-6-luna", "registry_mode": "easyicu.pi_engine.registry", "tools_called": {"pe_results_write": 1}, "guard_summary": {"passed": 1}}
    bridged = deliverables_bridge.bridge_deliverables(run_dir, stage, receipt)
    assert all(bridged.values())
    deliv = work / "deliverables"
    for req_name in ("manuscript.pdf", "result_tables.json", "analysis.py", "references.bib", "run.log"):
        assert (deliv / req_name).is_file()
    analysis_text = (deliv / "analysis.py").read_text(encoding="utf-8")
    _, marker, agent = analysis_text.partition(deliverables_bridge.AGENT_SECTION)
    assert marker and all(
        f"# {script}: unrecorded" in agent and f"# --- {script} ---" not in agent
        for script in ("01_cohort.py", "sandbox-0001/analysis.py")
    )
    assert not any("parquet" in p.name or "private_cohort" in p.name for p in deliv.rglob("*"))
    collected = collect_mod.collect_run(run_dir)
    assert collected["five_artifacts_valid"] is True
    assert collected["privacy"]["flagged"] is False
    assert collected["privacy"]["review_inputs_clear"] is True
    assert deliverables_bridge.scan_deliverables_smalln(run_dir) == "clear"


@pytest.mark.parametrize("qid", ["DE1", "E2_miiv", "E3"])
def test_headless_run_engine_pi_stub_e2e(qid: str, private_scratch: Path):
    run_dir = private_scratch / f"pi-{qid}-stub-e2e"
    cpus = ",".join(str(c) for c in sorted(os.sched_getaffinity(0))[:4])
    script = REPO_ROOT / "tools/pi_engine/run_engine_pi.sh"
    env = dict(os.environ)
    use_fake_registry = importlib.util.find_spec("easyicu.pi_engine.registry") is None
    env["PI_ENGINE_PYTHON"] = _make_subprocess_stub_python(private_scratch, use_fake_registry)
    proc = subprocess.run(
        [str(script), qid, str(run_dir), cpus, "--stub", "--synthetic"],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, f"run_engine_pi.sh failed: stdout={proc.stdout!r} stderr={proc.stderr!r}"
    stage = json.loads((run_dir / "stage.json").read_text(encoding="utf-8"))
    assert stage["qid"] == qid
    assert stage["arm"] == "pi"
    assert (run_dir / "PROMPT.md").is_file()
    events = (run_dir / "events.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(events) >= 3
    assert (run_dir / "work/receipts/deliverables.json").is_file()
    for name in ("manuscript.pdf", "result_tables.json", "analysis.py", "references.bib", "run.log"):
        assert (run_dir / "work/deliverables" / name).is_file()
    leak = json.loads((run_dir / "leak_check.json").read_text(encoding="utf-8"))
    assert leak == {"agent_hidden": True, "compute_hidden": True}
    meter = json.loads((run_dir / "meter.json").read_text(encoding="utf-8"))
    assert meter["arm"] == "pi"
    assert meter["engine"] == "pi"
    assert meter["offline_stub"] is True
    assert meter["requested_model"] == "gpt-6-luna"
    assert meter["model_receipt"] == "matched"
    assert meter["exit_code"] == 0
    assert meter["launch_error"] is None
    assert meter["small_cells"] == "clear"
    timing = json.loads((run_dir / "timing.json").read_text(encoding="utf-8"))
    assert timing["turn_wall_s"] is not None
    assert set(timing["split_s"]) == {"model", "tools_only", "other"}
    assert len((run_dir / "guard.jsonl").read_text(encoding="utf-8").strip().splitlines()) >= 3
    assert len((run_dir / "work/guard_log.jsonl").read_text(encoding="utf-8").strip().splitlines()) >= 3
    receipt = json.loads((run_dir / "work/receipts/run_receipt.json").read_text(encoding="utf-8"))
    assert receipt["engine"] == "pi"
    assert receipt["qid"] == qid
    assert len(receipt["engine_identity"]["pi_engine_tree_sha256"]) == 64
    collected = json.loads((run_dir / "collect.json").read_text(encoding="utf-8"))
    assert collected["five_artifacts_valid"] is True
    assert collected["privacy"]["flagged"] is False
    assert collected["privacy"]["review_inputs_clear"] is True


def test_live_codex_model_unavailable_exits_without_launch(monkeypatch, private_scratch: Path):
    launch_mod = sandbox_pi.import_s2432("launch")
    monkeypatch.delenv("PI_ENGINE_RELAY_BASE_URL", raising=False)
    monkeypatch.delenv("C180_RELAY_BASE_URL", raising=False)
    monkeypatch.setitem(sys.modules, "easyicu.pi_engine.registry", make_fake_registry())

    # Fake model list missing gpt-6-luna: check_codex_model must raise LaunchError with available IDs only
    def _fake_run_missing(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            args=["node"], returncode=2, stdout='{"ok": false, "available": ["gpt-6-sol", "gpt-6-astra"]}\n', stderr="",
        )

    monkeypatch.setattr(launch_pi.subprocess, "run", _fake_run_missing)
    run_dir = private_scratch / "pi-DE1-model-missing"
    cpus = ",".join(str(c) for c in sorted(os.sched_getaffinity(0))[:4])
    with pytest.raises(launch_mod.LaunchError) as exc_info:
        launch_pi.run_engine_pi("DE1", run_dir, cpus_spec=cpus, model="gpt-6-luna", stub=False, synthetic=True)
    msg = str(exc_info.value)
    assert "model_unavailable" in msg
    assert "gpt-6-sol,gpt-6-astra" in msg
    assert "gpt-6-luna" not in msg
    # Must NOT launch bwrap/gateway or create runtime/events/leak_check
    assert not (run_dir / "events.jsonl").exists()
    assert not (run_dir / "leak_check.json").exists()

    # Fake model list WITH gpt-6-luna passes check_codex_model
    def _fake_run_present(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            args=["node"], returncode=0, stdout='{"ok": true, "available": ["gpt-6-luna", "gpt-6-sol"]}\n', stderr="",
        )

    monkeypatch.setattr(launch_pi.subprocess, "run", _fake_run_present)
    avail = launch_pi.check_codex_model("gpt-6-luna", Path("/bin/true"), Path("/tmp"), launch_mod.LaunchError)
    assert avail == ["gpt-6-luna", "gpt-6-sol"]


def test_codex_bridge_offline_check_no_auth_and_auth_hidden(private_scratch: Path):
    # auth.json must be in both agent and compute hidden path probes
    auth_path = str(Path.home() / ".pi/agent/auth.json")
    assert auth_path in sandbox_pi.target_paths()
    assert auth_path in sandbox_pi.compute_hidden_paths()
    # Run codex_bridge.mjs offline with an empty auth path (never touches real ~/.pi/agent/auth.json)
    env = {
        **os.environ,
        "PI_ENGINE_NODE_MODULES": str(sandbox_pi.pi_node_modules()),
        "PI_ENGINE_AUTH_PATH": str(private_scratch / "nonexistent_auth.json"),
    }
    proc = subprocess.run(
        [str(sandbox_pi.node_binary()), str(TOOLS_PI_DIR / "codex_bridge.mjs"), "--check-offline", "gpt-6-luna"],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 2
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload == {"ok": False, "available": []}



@pytest.mark.parametrize("archive, verified, expected", [
    ("a" * 64, True, "cache"),
    ("a" * 64, False, "staged"),
    ("b" * 64, True, "staged"),
], ids=["verified-cache", "unverified-cache", "other-release"])
def test_gateway_binds_verified_demo_cache_only(monkeypatch, tmp_path: Path, archive, verified, expected):
    storage = importlib.import_module("easyicu.webserver.demo_source_storage")
    cache = tmp_path / "cache" / "raw"
    spec = types.SimpleNamespace(archive_sha256="a" * 64)
    monkeypatch.setattr(storage, "SOURCES", (spec,))
    monkeypatch.setattr(storage, "source_paths", lambda _spec: types.SimpleNamespace(raw=cache))
    monkeypatch.setattr(storage, "verified_public_demo_raw", lambda raw: spec if verified and raw == cache else None)
    stage = {"db": "miiv", "raw_directory": "demo-release", "archive_sha256": archive}
    source = gateway_pi.bound_source(tmp_path / "run", stage)
    if expected == "cache":
        assert source == {"database": "miiv", "path": str(cache), "format": "parquet", "binding": "public_demo"}
    else:
        assert source == {"database": "miiv", "path": str(tmp_path / "run/data/demo-release"), "format": "csv.gz"}


def test_gateway_writes_runnable_replay_of_successful_calls(monkeypatch, tmp_path: Path):
    registry = importlib.import_module("easyicu.pi_engine.registry")
    results = {"pe_data_sources": {"status": "ok"}, "pe_concepts_search": {"status": "error"}}
    monkeypatch.setattr(registry, "dispatch", lambda name, args, ctx: results[name])
    gw = types.SimpleNamespace(allowed_tools=set(results), run=tmp_path / "run", config=EngineConfig(engine="pi"),
                               source={"database": "miiv", "path": str(tmp_path / "src"), "format": "parquet"}, call_log=[],
                               failed_calls=[])
    for name in ("pe_data_sources", "pe_concepts_search"):
        gateway_pi.PiGateway.dispatch_tool(gw, name, {"query": "lactate"} if name != "pe_data_sources" else {})
    # The failed call keeps its arguments and what the agent saw, in a run-root file outside the workspace.
    failed = tmp_path / "run/failed_tool_calls.json"
    gateway_pi.PiGateway.write_failed_calls(gw, failed)
    assert json.loads(failed.read_text()) == [{"tool": "pe_concepts_search", "arguments": {"query": "lactate"},
                                               "error_code": None, "summary": None, "guard": None, "data": None}]
    assert failed.stat().st_mode & 0o777 == 0o600
    script = tmp_path / "run/work/code/pe_tool_replay.py"
    gateway_pi.PiGateway.write_replay(gw, script)
    workspace = tmp_path / "replay_ws"
    workspace.mkdir()
    proc = subprocess.run([sys.executable, str(script), str(workspace), str(tmp_path / "src")], capture_output=True,
                          text=True, env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.splitlines()[0].startswith("pe_data_sources ok")
    text = script.read_text()
    assert "pe_concepts_search" not in text
    # The deliverable names the source by database and format; a local path never ships in it.
    assert str(tmp_path) not in text and '"database": "miiv"' in text


@pytest.mark.parametrize("status", ["error", "ok"])
def test_guard_record_keeps_feedback_of_failed_calls_only(status: str):
    import threading
    from collections import Counter

    records = []
    decision = {"status": status, "error_code": "method_failed" if status == "error" else None, "guard": "passed",
                "summary": "The declared method could not run; see error_class.", "data": {"error_class": "ValueError"}}
    handler = object.__new__(gateway_pi._PiGatewayHandler)
    handler.server = types.SimpleNamespace(
        lock=threading.Lock(), calls=0, stamp=lambda *a: None, dispatch_tool=lambda name, args: decision,
        tool_call_counts=Counter(), guard_status_counts=Counter(), guard_sink="guard", event_sink="events",
        audit=lambda sink, rec: records.append((sink, rec)), utc_now=lambda: "t")
    handler._send = lambda *a: None
    handler._handle_tool({"name": "pe_methods_logistic", "arguments": {}})
    guard = [rec for sink, rec in records if sink == "guard"]
    events = [rec for sink, rec in records if sink == "events"]
    assert len(guard) == 1 and len(events) == 1
    assert ("summary" in guard[0] and guard[0]["data"] == {"error_class": "ValueError"}) is (status == "error")
    assert "summary" not in events[0] and "data" not in events[0]


def test_failed_typed_calls_record_structural_arguments_only():
    project = gateway_pi.typed_failure_arguments
    build = {"name": "t", "population": {"adult": True, "icu_stays": "first", "age_min": 18},
             "concepts": [{"key": "sep3_sofa1", "window": {"start_hours": 0, "end_hours": 24}, "aggregation": "max"}],
             "outcomes": ["death"], "note": "stay 30001234 of patient Smith"}
    logged = project("pe_data_build_table", build)
    assert logged["concepts"] == build["concepts"] and logged["population"] == build["population"]
    assert logged["outcomes"] == ["death"] and logged["note"] == "<text>"
    assert project("pe_sandbox_run_python", {"code": "print(df.head())"}) is None
    assert project("pe_results_write_manuscript", {"sections": {"title": "x"}}) is None
    assert project("pe_methods_logistic", {"model": {"outcome": "death", "covariates": ["lact"]}}) == \
        {"model": {"outcome": "death", "covariates": ["lact"]}}


def test_guard_record_of_a_failed_build_names_its_arguments():
    import threading
    from collections import Counter

    records = []
    decision = {"status": "error", "error_code": "pe_table_failed", "guard": "passed",
                "summary": "The cohort or a requested column could not be materialized.", "data": {}}
    handler = object.__new__(gateway_pi._PiGatewayHandler)
    handler.server = types.SimpleNamespace(
        lock=threading.Lock(), calls=0, stamp=lambda *a: None, dispatch_tool=lambda name, args: decision,
        tool_call_counts=Counter(), guard_status_counts=Counter(), guard_sink="guard", event_sink="events",
        audit=lambda sink, rec: records.append((sink, rec)), utc_now=lambda: "t")
    handler._send = lambda *a: None
    arguments = {"name": "t", "concepts": [{"key": "sep3_sofa1"}], "outcomes": ["death"]}
    handler._handle_tool({"name": "pe_data_build_table", "arguments": arguments})
    handler._handle_tool({"name": "pe_sandbox_run_python", "arguments": {"code": "print(1)"}})
    guard = [rec for sink, rec in records if sink == "guard"]
    assert guard[0]["arguments"] == arguments and "arguments" not in guard[1]
    assert all("arguments" not in rec for sink, rec in records if sink == "events")


def test_run_record_binds_the_engine_tree(tmp_path):
    import subprocess

    from launch_pi import engine_identity

    for top in ("src/easyicu/pi_engine", "tools/pi_engine"):
        (tmp_path / top).mkdir(parents=True)
        (tmp_path / top / "a.py").write_text("x = 1\n")
    (tmp_path / "src/easyicu/pi_engine/__pycache__").mkdir()
    (tmp_path / "src/easyicu/pi_engine/__pycache__/a.pyc").write_bytes(b"cache")
    (tmp_path / "src/easyicu/kernel.py").write_text("y = 1\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "t"],
                   check=True)
    first = engine_identity(tmp_path)
    assert len(first["commit"]) == 40 and first["engine_tree_dirty"] is False and first["engine_tree_files"] == 2
    assert first["source_tree_dirty"] is False
    # A tracked edit outside the engine roots (a kernel file) leaves the engine digest alone but marks the source.
    (tmp_path / "src/easyicu/kernel.py").write_text("y = 2\n")
    kernel_edit = engine_identity(tmp_path)
    assert kernel_edit["engine_tree_dirty"] is False and kernel_edit["source_tree_dirty"] is True
    (tmp_path / "src/easyicu/kernel.py").write_text("y = 1\n")
    (tmp_path / "src/easyicu/pi_engine/__pycache__/a.pyc").write_bytes(b"other cache")
    assert engine_identity(tmp_path)["pi_engine_tree_sha256"] == first["pi_engine_tree_sha256"]
    (tmp_path / "tools/pi_engine/a.py").write_text("x = 2\n")
    changed = engine_identity(tmp_path)
    assert changed["pi_engine_tree_sha256"] != first["pi_engine_tree_sha256"] and changed["engine_tree_dirty"] is True


def test_codex_bridge_forwards_the_developer_system_prompt(private_scratch: Path):
    # pi-coding-agent sends system_prompt.md plus skills as a developer item with no instructions.
    request = {
        "input": [
            {"role": "developer", "content": [{"type": "input_text", "text": "SYSTEM RULES"}, {"type": "input_text", "text": " + SKILL"}]},
            {"role": "user", "content": [{"type": "input_text", "text": "question"}]},
            {"type": "function_call", "call_id": "c1", "name": "pe_data_sources", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        ],
        "tools": [{"type": "function", "name": "pe_data_sources", "parameters": {"type": "object"}}],
    }
    script = (
        f"import {{ translate }} from {json.dumps((TOOLS_PI_DIR / 'codex_bridge_request.mjs').as_uri())};"
        "let s='';process.stdin.on('data',c=>s+=c).on('end',()=>{"
        "const out=translate(JSON.parse(s),{api:'a',provider:'p',id:'m'},0);"
        "process.stdout.write(JSON.stringify(out));});"
    )
    proc = run_node(str(sandbox_pi.node_binary()), script, module=True,
                    stdin_data=json.dumps(request), timeout=30)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    assert out["systemPrompt"] == "SYSTEM RULES + SKILL"
    assert [message["role"] for message in out["messages"]] == ["user", "assistant", "toolResult"]
    assert out["messages"][2]["toolName"] == "pe_data_sources" and out["tools"][0]["name"] == "pe_data_sources"
    with_instructions = json.dumps({**request, "instructions": "BASE"})
    proc = run_node(str(sandbox_pi.node_binary()), script, module=True,
                    stdin_data=with_instructions, timeout=30)
    assert json.loads(proc.stdout)["systemPrompt"] == "BASE\n\nSYSTEM RULES + SKILL"
    bridge = (TOOLS_PI_DIR / "codex_bridge.mjs").read_text()
    assert "translate(req, model)" in bridge and "req.instructions ||" not in bridge
