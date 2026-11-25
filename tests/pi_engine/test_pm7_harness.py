"""Tests for PM7 headless engine=pi S2432 harness (staging, leak self-test, collector on stub output)."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_PI_DIR = REPO_ROOT / "tools/pi_engine"
if str(TOOLS_PI_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_PI_DIR))

from easyicu.pi_engine.contracts import (  # noqa: E402
    Definition,
    EngineConfig,
    Estimate,
    FlowStep,
    ResultsDocument,
    ToolContext,
)
import deliverables_bridge  # noqa: E402
import registry_bridge  # noqa: E402
import sandbox_pi  # noqa: E402
import stage_pi  # noqa: E402


@pytest.fixture
def private_scratch():
    """Create a private temp directory inside the repo worktree (outside /tmp and /dev/shm)."""
    base = REPO_ROOT / ".pm7_pytest_scratch"
    base.mkdir(mode=0o700, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="run-", dir=str(base)))
    try:
        yield scratch
    finally:
        # Unfreeze read-only staged dirs (0o555/0o444) before removal.
        for path in sorted(scratch.rglob("*"), reverse=True):
            try:
                if path.is_dir():
                    path.chmod(0o700)
                elif not path.is_symlink():
                    path.chmod(0o600)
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


def _load_s2432_modules():
    harness = str(sandbox_pi.s2432_harness_dir())
    if harness not in sys.path:
        sys.path.insert(0, harness)
    return importlib.import_module("meter"), importlib.import_module("collect")


def test_staging_synthetic_and_verify(private_scratch: Path):
    meter_mod, _ = _load_s2432_modules()
    run_dir = private_scratch / "pi-DE1-stage"
    meta = stage_pi.stage_synthetic_run("DE1", 1, run_dir, scratch_parent=private_scratch)

    assert meta["arm"] == "pi"
    assert meta["engine"] == "pi"
    assert meta["qid"] == "DE1"
    assert meta["literature_staged"] is True
    assert not (run_dir / "skills/sitecustomize.py").exists()
    for sub in ("tables", "results", "figures", "manuscript", "code", "receipts", "deliverables"):
        assert (run_dir / "work" / sub).is_dir()

    # S2432's unmodified verify_stage must accept the staged manifests and prompt.
    meter_mod.verify_stage(run_dir, meta)

    # Run roots under /tmp must be rejected.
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


def test_leak_self_test_on_agent_and_compute_mount_plans(private_scratch: Path):
    run_dir = private_scratch / "pi-DE1-mounts"
    stage_pi.stage_synthetic_run("DE1", 1, run_dir, scratch_parent=private_scratch)
    for name in ("runtime", "bridge", "pi_config", "pi_config/pi_skills"):
        (run_dir / name).mkdir(mode=0o700, exist_ok=True)
    prompt_file = run_dir / "pi_config/system_prompt.md"
    catalog_file = run_dir / "pi_config/tool_catalog.json"
    prompt_file.write_text("Synthetic system prompt\n", encoding="utf-8")
    catalog_file.write_text("[]\n", encoding="utf-8")

    agent_cmd = sandbox_pi.agent_command(
        run_dir,
        run_dir / "bridge",
        sandbox_pi.node_binary(),
        sandbox_pi.pi_node_modules(),
        system_prompt_file=prompt_file,
        tool_catalog_file=catalog_file,
        pi_skills_dir=run_dir / "pi_config/pi_skills",
    )
    compute_cmd = sandbox_pi.compute_command(run_dir, 1, ["/bin/true"])

    assert sandbox_pi.leak_probe(agent_cmd[: agent_cmd.index("--")], sandbox_pi.target_paths()) is True
    assert sandbox_pi.leak_probe(
        compute_cmd[: compute_cmd.index("--")], sandbox_pi.compute_hidden_paths()
    ) is True


def test_registry_bridge_toggles_and_guard(private_scratch: Path):
    cfg = EngineConfig(
        engine="pi",
        disabled_tool_groups=("validators",),
        disabled_tools=("pe_sandbox_run_python",),
        raw_tables_mode=True,
    )
    names = {spec.name for spec in registry_bridge.all_tools(cfg)}
    assert "pe_validators_check" not in names
    assert "pe_sandbox_run_python" not in names
    assert "pe_data_describe" in names

    cat = registry_bridge.catalog(cfg)
    assert {entry["name"] for entry in cat} == names
    assert all("parameters" in entry and "description" in entry for entry in cat)

    ws = private_scratch / "ws"
    ws.mkdir()
    ctx = ToolContext(
        session_id="sess-test",
        run_id="run-test",
        workspace=ws,
        source={"database": "miiv", "path": str(ws), "format": "csv.gz"},
        config=cfg,
        guard_log=ws / "guard_log.jsonl",
    )
    ok_reply = registry_bridge.dispatch("pe_data_describe", {"include_docs": False}, ctx)
    assert ok_reply["status"] == "ok"
    assert ok_reply["guard"] in ("passed", "redacted", "blocked")

    err_reply = registry_bridge.dispatch("pe_nonexistent_tool", {}, ctx)
    assert err_reply["status"] == "error"
    assert err_reply["guard"] in ("passed", "redacted", "blocked")

    bad_params = registry_bridge.dispatch("pe_data_describe", {"unexpected_field": 1}, ctx)
    assert bad_params["status"] == "error"

    lines = (ws / "guard_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    assert all(json.loads(line)["run_id"] == "run-test" for line in lines)


def test_deliverables_bridge_and_s2432_collector(private_scratch: Path):
    _, collect_mod = _load_s2432_modules()
    run_dir = private_scratch / "pi-DE1-bridge"
    stage = stage_pi.stage_synthetic_run("DE1", 1, run_dir, scratch_parent=private_scratch)
    work = run_dir / "work"

    # Populate workspace in pi_engine layout (without writing deliverables/ directly).
    doc = ResultsDocument(
        question="Synthetic bridge test",
        database="miiv",
        cohort_flow=[FlowStep(step="eligible", n=40), FlowStep(step="analysis", n=30, excluded=10)],
        definitions=[Definition(role="population", key="age"), Definition(role="outcome", key="death")],
        estimates=[
            Estimate(
                id="primary",
                label="Primary synthetic RR",
                measure="RR",
                estimate=1.15,
                ci_low=0.90,
                ci_high=1.45,
                n=30,
                events=10,
                method="synthetic",
            )
        ],
    )
    (work / "results/result_tables.json").write_text(json.dumps(doc.model_dump(), indent=2), encoding="utf-8")
    (work / "code/analysis.py").write_text("def main():\n    return 30\n", encoding="utf-8")
    (work / "manuscript/references.bib").write_text(
        "@article{synth2026, author={Test}, title={Synthetic}, year={2026}}\n", encoding="utf-8"
    )
    tex = work / "tmp/manuscript.tex"
    tex.write_text(
        "\\documentclass{article}\\pagestyle{empty}\\begin{document}Cohort n = 30.\\end{document}\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["pdflatex", "-halt-on-error", "-interaction=batchmode", f"-output-directory={work / 'tmp'}", str(tex)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    shutil.copyfile(work / "tmp/manuscript.pdf", work / "manuscript/manuscript.pdf")
    (run_dir / "events.jsonl").write_text("", encoding="utf-8")
    (run_dir / "codex.stderr.log").write_text("", encoding="utf-8")

    receipt = {"model": "gpt-6-luna", "registry_mode": "pm7_stub_registry", "tools_called": {"pe_results_write": 1}, "guard_summary": {"blocked": 1}}
    bridged = deliverables_bridge.bridge_deliverables(run_dir, stage, receipt)
    assert all(bridged.values())

    collected = collect_mod.collect_run(run_dir)
    assert collected["five_artifacts_valid"] is True
    assert collected["privacy"]["flagged"] is False
    assert collected["privacy"]["review_inputs_clear"] is True
    assert deliverables_bridge.scan_deliverables_smalln(run_dir) == "clear"


def test_headless_run_engine_pi_stub_e2e(private_scratch: Path):
    """Run tools/pi_engine/run_engine_pi.sh end-to-end with real pi 1.6.0, stub model, and S2432 collector."""
    run_dir = private_scratch / "pi-DE1-stub-e2e"
    cpus = ",".join(str(c) for c in sorted(os.sched_getaffinity(0))[:4])
    script = REPO_ROOT / "tools/pi_engine/run_engine_pi.sh"
    proc = subprocess.run(
        [str(script), "DE1", str(run_dir), cpus, "--stub", "--synthetic"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"run_engine_pi.sh failed: stdout={proc.stdout!r} stderr={proc.stderr!r}"

    leak = json.loads((run_dir / "leak_check.json").read_text(encoding="utf-8"))
    assert leak == {"agent_hidden": True, "compute_hidden": True}

    meter = json.loads((run_dir / "meter.json").read_text(encoding="utf-8"))
    assert meter["arm"] == "pi"
    assert meter["engine"] == "pi"
    assert meter["offline_stub"] is True
    assert meter["requested_model"] == "gpt-6-luna"
    assert meter["effort"] == "medium"
    assert meter["model_receipt"] == "matched"
    assert meter["wall_limit_seconds"] == 2100
    assert meter["exit_code"] == 0
    assert meter["launch_error"] is None
    assert meter["small_cells"] == "clear"

    timing = json.loads((run_dir / "timing.json").read_text(encoding="utf-8"))
    assert timing["turn_wall_s"] is not None
    assert set(timing["split_s"]) == {"model", "tools_only", "other"}

    guard_lines = (run_dir / "guard.jsonl").read_text(encoding="utf-8").strip().splitlines()
    ws_guard_lines = (run_dir / "work/guard_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(guard_lines) >= 3
    assert len(ws_guard_lines) >= 3

    receipt = json.loads((run_dir / "work/receipts/run_receipt.json").read_text(encoding="utf-8"))
    assert receipt["engine"] == "pi"
    assert receipt["qid"] == "DE1"
    assert receipt["model"] == "gpt-6-luna"
    assert "pe_results_write" in receipt["tools_called"]

    collected = json.loads((run_dir / "collect.json").read_text(encoding="utf-8"))
    assert collected["five_artifacts_valid"] is True
    assert collected["privacy"]["flagged"] is False
    assert collected["privacy"]["review_inputs_clear"] is True


def test_real_registry_delegation_and_skill_filtering(monkeypatch, tmp_path: Path):
    """Verify registry_bridge delegates automatically once easyicu.pi_engine.registry lands."""
    import types

    calls = []
    fake_reg = types.ModuleType("easyicu.pi_engine.registry")
    fake_reg.all_tools = lambda cfg: ["fake_spec"]
    fake_reg.catalog = lambda cfg: [{"name": "pe_fake_tool", "description": "fake", "parameters": {"type": "object"}}]

    def _fake_dispatch(name, args, ctx):
        calls.append((name, args))
        return {"status": "ok", "summary": "delegated", "data": {}, "files": [], "guard": "passed"}

    fake_reg.dispatch = _fake_dispatch
    monkeypatch.setitem(sys.modules, "easyicu.pi_engine.registry", fake_reg)

    cfg = EngineConfig(engine="pi", disabled_skills=("skip_me",))
    assert registry_bridge.using_real_registry() is True
    assert registry_bridge.all_tools(cfg) == ["fake_spec"]
    assert registry_bridge.catalog(cfg)[0]["name"] == "pe_fake_tool"

    ctx = ToolContext(
        session_id="s",
        run_id="r",
        workspace=tmp_path,
        source={"database": "miiv", "path": str(tmp_path), "format": "csv.gz"},
        config=cfg,
        guard_log=tmp_path / "guard_log.jsonl",
    )
    out = registry_bridge.dispatch("pe_fake_tool", {"x": 1}, ctx)
    assert out["summary"] == "delegated"
    assert calls == [("pe_fake_tool", {"x": 1})]

    skills_dir = tmp_path / "pi_skills"
    skills_dir.mkdir()
    (skills_dir / "keep_me.md").write_text("# Keep\n", encoding="utf-8")
    (skills_dir / "skip_me.md").write_text("# Skip\n", encoding="utf-8")
    kept = registry_bridge.filter_staged_skills(skills_dir, cfg)
    assert [p.name for p in kept] == ["keep_me.md"]

