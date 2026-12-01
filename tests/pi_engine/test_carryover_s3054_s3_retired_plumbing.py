"""Carryover S3054 shard-3 (rows 55-71) retirement-boundary tests on pi_engine.

Covers the runtime and module-isolation retirement boundaries for shard-3
dropped legacy plumbing rows (S3054-055..059, S3054-061..068, S3054-070..071).
Row 60 (approval_stops -> X08/X10), Row 69 (run_authority still reached via
service.py:3228 _stale_details -> X03/X56 + X10), and the non-ICU scope-refusal
header item are PLANNED.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from easyicu.pi_engine import receipts, registry, workspace
from easyicu.pi_engine.contracts import ENGINE_TOOL_PREFIX, EngineConfig
from easyicu.webserver import jobs, study_contexts
from easyicu.webserver.pi_copilot import service as service_mod
from easyicu.webserver.pi_copilot.contracts import PiCopilotError
from easyicu.webserver.pi_copilot.gateway import PiGatewayClient
from easyicu.webserver.pi_copilot.service import PiCopilotService
from easyicu.webserver.pi_copilot.tools import execute_tool

_REPO_ROOT = Path(__file__).resolve().parents[2]
_APP = _REPO_ROOT / "src/easyicu/webserver/pi_copilot/node_app"
_PINNED_DEPS = (
    Path.home()
    / "easyicu_dev9/m1/code_b1a43dbee/src/easyicu/webserver/pi_copilot/node_app/node_modules"
)

_RETIRED_SHARD3_MODULES = frozenset(
    {
        # Row 55: reserved host-bound cohort product ownership & step-slot naming
        "easyicu.research_agent.contracts.primary_cohort",
        # Row 56: deterministic code-gate stamp & quarantine-retirement state machine
        "easyicu.research_agent.gates.concept",
        # Row 57: static AST dataflow / StepPlausibilityAuthority
        "easyicu.research_agent.gates.plausibility_obligation",
        # Row 58: static AST control-flow proof on invalid_pair_n/discordant_n
        "easyicu.research_agent.gates.provenance_fail_closed",
        # Row 61: RepairCoordinator / StepRepairBudget / RepairAuthorityBinding
        "easyicu.research_agent.repairs.coordination",
        # Row 62: manuscript_audit_repair host-convergence & fallback splice
        "easyicu.research_agent.reporting.manuscript_audit_repair",
        # Row 63: monolithic ResearchAgentPipeline
        "easyicu.research_agent.pipeline",
        # Row 64: legacy run_execute_phase step-wave loop
        "easyicu.research_agent.execution.phase",
        # Row 65: ProgressivePlannerAgent
        "easyicu.research_agent.agents.progressive_planner",
        # Row 66: date-stamped SubmissionProfile presets
        "easyicu.research_agent.orchestration.profiles",
        # Row 67: legacy write_phase driver
        "easyicu.research_agent.reporting.write_phase",
        # Rows 68-70: legacy copilot web-shell authority & workflow snapshot modules
        "easyicu.webserver.pi_copilot.turn_authority",
        "easyicu.webserver.pi_copilot.run_authority",
        "easyicu.webserver.pi_copilot.workflow",
    }
)

_ALLOWED_PREFLIGHT_CALLS = Counter([
    "src/easyicu/pi_engine/repairs/registry.py:advisories:_lossy_numeric_coercion_findings",
    "src/easyicu/pi_engine/repairs/registry.py:advisories:_scalar_cast_before_reduction_findings",
    "src/easyicu/pi_engine/validators_w2b.py:_coercion:_lossy_numeric_coercion_findings",
    "src/easyicu/pi_engine/validators_w2b.py:_coercion:_scalar_cast_before_reduction_findings",
    "src/easyicu/pi_engine/validators_w2b.py:_imputation:_single_imputation_findings",
])

_STUB_MODEL_JS = """
const stubChunk = (content) => ({
  id: "chatcmpl-s3-stub",
  object: "chat.completion.chunk",
  created: 1,
  model: "synthetic",
  choices: [{ index: 0, delta: { role: "assistant", content }, finish_reason: "stop" }],
  usage: { prompt_tokens: 8, completion_tokens: 4, total_tokens: 12 },
});
globalThis.fetch = async (input) => {
  const url = typeof input === "string" ? input : input.url;
  if (url !== "http://127.0.0.1:1/v1/chat/completions") {
    throw new Error("Unexpected model endpoint: " + url);
  }
  const body = `data: ${JSON.stringify(stubChunk("Synthetic pi-engine reply."))}\\n\\ndata: [DONE]\\n\\n`;
  return new Response(body, { headers: { "Content-Type": "text/event-stream" } });
};
""".lstrip()


@pytest.fixture
def s3_offline_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Self-contained offline PiCopilotService backed by a stubbed real main.mjs sidecar."""
    deps = Path(os.environ.get("PM4_PI_NODE_MODULES", str(_PINNED_DEPS)))
    node_bin = shutil.which("node")
    if not deps.is_dir() or not node_bin:
        pytest.skip(f"pinned pi runtime missing: {deps}")

    app = tmp_path / "node_app"
    shutil.copytree(_APP, app, ignore=shutil.ignore_patterns("node_modules"))
    (app / "node_modules").symlink_to(deps)
    shutil.copyfile(_APP.parent / "tool_catalog.json", tmp_path / "tool_catalog.json")
    (app / "shared").mkdir(exist_ok=True)
    shutil.copyfile(
        _APP.parents[1] / "static/js/screens-guided-pi-research-draft.js",
        app / "shared/screens-guided-pi-research-draft.cjs",
    )
    (app / "src/model-fixture.mjs").write_text(_STUB_MODEL_JS, encoding="utf-8")
    entry = app / "src/main.mjs"
    entry.write_text(
        'import "./model-fixture.mjs";\n' + entry.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    gateway = PiGatewayClient(
        app_dir=app,
        session_dir=tmp_path / "sessions",
        cwd=tmp_path / "workspace",
        environ={
            "PATH": str(Path(node_bin).parent),
            "TMPDIR": str(tmp_path),
            "EASYICU_PI_API_KEY": "offline-fixture-key",
            "EASYICU_PI_PROVIDER": "easyicu-local",
            "EASYICU_PI_BASE_URL": "http://127.0.0.1:1/v1",
            "EASYICU_PI_MODEL": "synthetic",
            "EASYICU_PI_API": "openai-completions",
        },
    )
    monkeypatch.setattr(gateway, "_runtime_integrity_status", lambda **_: True)
    orig_status = gateway.installation_status
    monkeypatch.setattr(
        gateway,
        "installation_status",
        lambda: {**orig_status(), "provider_connection_verified": True},
    )
    service = PiCopilotService(gateway=gateway, store_path=tmp_path / "copilot.json")
    monkeypatch.setattr(service, "_provider_gate", lambda **_: {})
    try:
        yield service
    finally:
        proc = gateway._process
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


def _fail_retired(name: str):
    def _boom(*_args, **_kwargs):
        raise AssertionError(f"retired legacy plumbing invoked on engine_pi: {name}")

    return _boom


def _wait_job(job_id: str) -> None:
    job = jobs.MANAGER.get(job_id)
    assert job is not None
    deadline = time.monotonic() + 30
    while job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert job.status == "done", f"expected done, got {job.status}: {job.error}"


def _init_pi_project(service: PiCopilotService, project: str) -> None:
    study = study_contexts.upsert_context({"title": project})
    service.project_store.bind(project, study["id"])
    service.set_engine_config(project, EngineConfig(engine="pi"))


def test_s3054_rows_68_70_engine_pi_bypasses_legacy_turn_authority_and_workflow_projection(
    s3_offline_sidecar: PiCopilotService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Engine-pi turns skip phrase-keyed turn_authority and workflow snapshot projection."""
    service = s3_offline_sidecar
    project = "proj-s3-retired"
    _init_pi_project(service, project)
    session = service.create_session(
        project_id=project,
        agent_mode="research",
        external_llm_opt_in=True,
        title="s3",
    )["session"]
    session_id = session["session_id"]

    # Tripwires for Row 68 (turn_authority) and Row 70 (workflow projection)
    monkeypatch.setattr(
        service_mod, "infer_explicit_turn_actions", _fail_retired("turn_authority")
    )
    monkeypatch.setattr(
        service_mod,
        "build_project_workflow_projection",
        _fail_retired("workflow.build_project_workflow_projection"),
    )

    # Normal turn with legacy one-shot authorization phrase + legacy allowed_actions
    turn = service.send_message(
        session_id,
        project_id=project,
        message="Please proceed with formal plan generation and start extraction now.",
        allowed_actions=("run_formal_plan_generation",),
        message_origin="typed",
    )
    assert turn["job_id"]
    _wait_job(turn["job_id"])
    assert service.list_engine_runs(project)

    # Second turn with legacy extraction phrase also skips turn_authority
    second = service.send_message(
        session_id,
        project_id=project,
        message="Confirm and execute data extraction immediately.",
        allowed_actions=("run_cohort_extraction",),
        message_origin="typed",
    )
    _wait_job(second["job_id"])
    assert len(service.list_engine_runs(project)) >= 2


def test_s3054_rows_68_to_70_execute_tool_rejects_legacy_non_pe_tools_on_engine_pi(
    tmp_path: Path,
) -> None:
    """Pi-engine execute_tool rejects legacy non-pe_ tools before legacy _DISPATCH."""
    run = workspace.EngineWorkspace(tmp_path, "proj-s3", "study-s3").create_run(
        session_id="sess-s3",
        run_id="s3-tool-gate",
        source={},
        config=EngineConfig(engine="pi"),
    )
    receipt = receipts.RunReceipt(
        run, model={"provider": "stub", "id": "stub-model"}, allowed_tools=()
    )
    ctx = SimpleNamespace(
        pi_engine_receipt=receipt,
        assert_authority_fresh=lambda: None,
    )

    for legacy_tool in ("easyicu_inspect_workflow", "easyicu_run_analysis"):
        with pytest.raises(PiCopilotError) as exc_info:
            execute_tool(legacy_tool, {}, ctx)  # type: ignore[arg-type]
        assert exc_info.value.code == "pi_engine_tool_required"


def test_s3054_rows_70_71_main_mjs_bypasses_legacy_post_tool_finalization_on_engine_pi(
    s3_offline_sidecar: PiCopilotService,
) -> None:
    """Live main.mjs sidecar skips post-tool-finalization and owner_context on piEngine."""
    service = s3_offline_sidecar
    ptf_path = service.gateway.app_dir / "src/post-tool-finalization.mjs"
    tripwired = ptf_path.read_text(encoding="utf-8")

    # Instrument the temporary sidecar copy so any call into retired helpers throws
    for fn_name in (
        "hostPostToolFinalization",
        "quickAnswerTurn",
        "quickAnswerOfferReply",
    ):
        pattern = rf"(export\s+(?:async\s+)?function\s+{fn_name}\s*\([^)]*\)\s*\{{)"
        replaced, count = re.subn(
            pattern,
            rf'\1 throw new Error("RETIRED_PTF_CALLED:{fn_name}");',
            tripwired,
            count=1,
        )
        assert count == 1, f"expected export function {fn_name} in {ptf_path}"
        tripwired = replaced
    ptf_path.write_text(tripwired, encoding="utf-8")

    # Also instrument currentTurnOwnerContext in the temporary main.mjs copy
    main_path = service.gateway.app_dir / "src/main.mjs"
    main_wired, owner_hits = re.subn(
        r"(async\s+function\s+currentTurnOwnerContext\s*\([^)]*\)\s*\{)",
        r'\1 throw new Error("RETIRED_OWNER_CONTEXT_CALLED");',
        main_path.read_text(encoding="utf-8"),
        count=1,
    )
    assert owner_hits == 1
    main_path.write_text(main_wired, encoding="utf-8")

    project = "proj-s3-ptf"
    _init_pi_project(service, project)
    session = service.create_session(
        project_id=project,
        agent_mode="research",
        external_llm_opt_in=True,
        title="ptf",
    )["session"]
    turn = service.send_message(
        session["session_id"],
        project_id=project,
        message="Summarize baseline ICU readiness.",
        message_origin="typed",
    )
    _wait_job(turn["job_id"])
    detail = service.get_session(session["session_id"], project_id=project)
    transcript = detail["session"]["transcript"]
    assistant_msgs = [m for m in transcript if m.get("role") == "assistant"]
    assert assistant_msgs


def test_s3054_rows_55_to_67_pi_engine_imports_no_retired_plumbing_and_catalog_is_pe_scoped() -> (
    None
):
    """Static import & live catalog boundary for retired shard-3 legacy modules."""
    roots = (_REPO_ROOT / "src/easyicu/pi_engine", _REPO_ROOT / "tools/pi_engine")
    retired_imports: list[str] = []
    preflight_attrs: Counter[str] = Counter()

    for root in roots:
        for py_file in sorted(root.rglob("*.py")):
            rel = py_file.relative_to(_REPO_ROOT).as_posix()
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for mod in _RETIRED_SHARD3_MODULES:
                            if alias.name == mod or alias.name.startswith(f"{mod}."):
                                retired_imports.append(
                                    f"{rel}:{node.lineno}:{alias.name}"
                                )
                elif isinstance(node, ast.ImportFrom):
                    base = node.module or ""
                    for alias in node.names:
                        full = f"{base}.{alias.name}" if base else alias.name
                        for mod in _RETIRED_SHARD3_MODULES:
                            if base == mod or full == mod or base.startswith(f"{mod}."):
                                retired_imports.append(f"{rel}:{node.lineno}:{full}")
                elif (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "preflight"
                ):
                    owner = parents[node]
                    while not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                        owner = parents[owner]
                    name = "<module>" if isinstance(owner, ast.Module) else owner.name
                    preflight_attrs[f"{rel}:{name}:{node.attr}"] += 1

    assert not retired_imports, (
        f"Retired shard-3 modules imported in pi_engine: {retired_imports}"
    )

    # Row 59: preflight is limited to the scientific checks and their repair callers.
    assert preflight_attrs == _ALLOWED_PREFLIGHT_CALLS, (
        f"Unexpected preflight callers: {preflight_attrs - _ALLOWED_PREFLIGHT_CALLS}; "
        f"missing: {_ALLOWED_PREFLIGHT_CALLS - preflight_attrs}"
    )

    # Live pi_engine catalog registers only pe_-prefixed tools
    catalog = registry.catalog(EngineConfig(engine="pi"))
    assert catalog
    assert all(entry["name"].startswith(ENGINE_TOOL_PREFIX) for entry in catalog)
