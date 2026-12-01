"""Whole-tree cancellation tests for engine=pi runs (subagent + sandbox process groups)."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from easyicu.pi_engine import cancel, config, guard, registry, workspace
from easyicu.webserver import jobs, study_contexts
from easyicu.webserver.pi_copilot.gateway import PiGatewayClient
from easyicu.webserver.pi_copilot.service import PiCopilotService
from easyicu.webserver.routes import jobs as job_routes

_REPO_ROOT = Path(__file__).resolve().parents[2]
_APP = _REPO_ROOT / "src/easyicu/webserver/pi_copilot/node_app"
_PINNED_DEPS = Path.home() / "easyicu_dev9/m1/code_b1a43dbee/src/easyicu/webserver/pi_copilot/node_app/node_modules"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.exists():
        try:
            text = stat_path.read_text(encoding="utf-8", errors="ignore")
            state = text.rsplit(")", 1)[1].strip().split()[0]
            return state not in ("Z", "X")
        except (OSError, IndexError):
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _pgid_alive(pgid: int) -> bool:
    if pgid <= 0 or pgid == os.getpgrp():
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _write_subagent_stub_extension(path: Path, marker_file: Path, grandchild_file: Path, *, ignore_sigterm: bool) -> None:
    sigterm_line = 'process.on("SIGTERM", () => {});' if ignore_sigterm else ""
    gc_script = (
        "import signal, time\n"
        + ("signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" if ignore_sigterm else "")
        + "time.sleep(60)\n"
    )
    code = f"""
import * as fs from "node:fs";
import {{ spawn }} from "node:child_process";
import {{ createAssistantMessageEventStream }} from "@earendil-works/pi-ai";

export default function (pi) {{
  pi.registerProvider("easyicu-local", {{
    baseUrl: "http://127.0.0.1:1/v1",
    apiKey: "offline-fixture-key",
    api: "openai-completions",
    models: [{{
      id: "synthetic",
      name: "synthetic",
      reasoning: false,
      input: ["text"],
      cost: {{ input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }},
      contextWindow: 128000,
      maxTokens: 4096,
    }}],
    streamSimple(model, _context, options) {{
      const stream = createAssistantMessageEventStream();
      {sigterm_line}
      const gc = spawn({json.dumps(sys.executable)}, ["-c", {json.dumps(gc_script)}], {{
        stdio: "ignore",
      }});
      if (gc.pid) {{
        fs.writeFileSync({json.dumps(str(grandchild_file))}, String(gc.pid), "utf8");
      }}
      fs.writeFileSync({json.dumps(str(marker_file))}, String(process.pid), "utf8");
      const timer = setTimeout(() => {{
        const msg = {{
          role: "assistant",
          content: [{{ type: "text", text: "finished" }}],
          api: model.api,
          provider: model.provider,
          model: model.id,
          usage: {{ input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2, cost: {{ input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 }} }},
          stopReason: "stop",
          timestamp: Date.now(),
        }};
        stream.push({{ type: "done", reason: "stop", message: msg }});
        stream.end();
      }}, 60000);
      options?.signal?.addEventListener("abort", () => {{
        clearTimeout(timer);
      }}, {{ once: true }});
      return stream;
    }},
  }});
}}
"""
    path.write_text(code.strip() + "\n", encoding="utf-8")


def _write_main_model_fixture(path: Path) -> None:
    code = """
globalThis.fetch = async (input, init) => {
  const url = typeof input === "string" || input instanceof URL ? String(input) : input.url;
  if (url !== "http://127.0.0.1:1/v1/chat/completions") throw new Error("Unexpected model endpoint");
  const body = JSON.parse(init?.body ?? await input.text());
  const last = body.messages.at(-1);
  const delta = last.role === "tool" ? { content: "Done." } : {
    role: "assistant",
    tool_calls: [
      {
        index: 0,
        id: "call_subagent",
        type: "function",
        function: {
          name: "subagent",
          arguments: JSON.stringify({ agent: "analyst", task: "Run long synthetic stub turn" }),
        },
      },
      {
        index: 1,
        id: "call_sandbox",
        type: "function",
        function: {
          name: "pe_sandbox_run_python",
          arguments: JSON.stringify({ code: "import time\\ntime.sleep(60)\\n" }),
        },
      },
    ],
  };
  const finish_reason = last.role === "tool" ? "stop" : "tool_calls";
  const chunk = {
    id: "synthetic-cancel",
    object: "chat.completion.chunk",
    created: 1,
    model: body.model,
    choices: [{ index: 0, delta, finish_reason }],
  };
  const events = `data: ${JSON.stringify(chunk)}\\n\\ndata: [DONE]\\n\\n`;
  return new Response(events, { headers: { "Content-Type": "text/event-stream" } });
};
"""
    path.write_text(code.strip() + "\n", encoding="utf-8")


def _build_offline_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, subagent_ext: Path) -> tuple[PiCopilotService, PiGatewayClient]:
    dependencies = Path(os.environ.get("PM4_PI_NODE_MODULES", str(_PINNED_DEPS)))
    if not dependencies.is_dir() or not shutil.which("node") or not shutil.which("bwrap"):
        pytest.skip("Pinned Pi runtime, node, and bwrap are required.")
    pi_cli = dependencies / "@earendil-works/pi-coding-agent/dist/bundle/cli.js"
    if not pi_cli.is_file():
        pytest.skip("Pinned Pi CLI bundle is required.")

    app = tmp_path / "node_app"
    shutil.copytree(_APP, app, ignore=shutil.ignore_patterns("node_modules"))
    (app / "node_modules").symlink_to(dependencies, target_is_directory=True)
    shutil.copyfile(_APP.parent / "tool_catalog.json", tmp_path / "tool_catalog.json")
    (app / "shared").mkdir()
    shutil.copyfile(_APP.parents[1] / "static/js/screens-guided-pi-research-draft.js", app / "shared/screens-guided-pi-research-draft.cjs")
    _write_main_model_fixture(app / "src/model-fixture.mjs")
    entry = app / "src/main.mjs"
    entry.write_text('import "./model-fixture.mjs";\n' + entry.read_text(encoding="utf-8"), encoding="utf-8")

    agents_dir = tmp_path / "agents"
    agents_dir.mkdir()
    (agents_dir / "analyst.md").write_text(
        "---\nname: analyst\ndescription: Synthetic analyst.\ntools: pe_sandbox_run_python\nmodel: easyicu-local/synthetic\n---\nRun the delegated task.\n",
        encoding="utf-8",
    )
    pi_agent_dir = tmp_path / "pi_agent_dir"
    pi_agent_dir.mkdir()

    gateway = PiGatewayClient(
        app_dir=app,
        session_dir=tmp_path / "sessions",
        cwd=tmp_path / "workspace",
        environ={
            "PATH": str(Path(shutil.which("node")).parent) + ":/usr/bin:/bin",
            "TMPDIR": str(tmp_path),
            "EASYICU_PI_API_KEY": "offline-fixture-key",
            "EASYICU_PI_PROVIDER": "easyicu-local",
            "EASYICU_PI_BASE_URL": "http://127.0.0.1:1/v1",
            "EASYICU_PI_MODEL": "synthetic",
            "EASYICU_PI_API": "openai-completions",
            "EASYICU_PI_CLI": str(pi_cli),
            "EASYICU_PI_SUBAGENT_EXTENSIONS": str(subagent_ext),
            "EASYICU_PI_AGENTS_DIR": str(agents_dir),
            "EASYICU_PI_CANCEL_GRACE_MS": "500",
            "PI_CODING_AGENT_DIR": str(pi_agent_dir),
            "PI_OFFLINE": "1",
        },
    )
    monkeypatch.setattr(gateway, "_runtime_integrity_status", lambda **_: True)
    inst = gateway.installation_status
    monkeypatch.setattr(gateway, "installation_status", lambda: {**inst(), "provider_connection_verified": True})
    service = PiCopilotService(gateway=gateway, store_path=tmp_path / "copilot.json")
    monkeypatch.setattr(service, "_provider_gate", lambda **_: {})
    return service, gateway


@pytest.mark.parametrize("ignore_sigterm", [False, True], ids=["normal", "sigterm-ignoring"])
def test_cancel_api_kills_subagent_and_sandbox_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ignore_sigterm: bool) -> None:
    marker_file = tmp_path / "subagent_ready.pid"
    grandchild_file = tmp_path / "subagent_grandchild.pid"
    subagent_ext = tmp_path / "subagent_stub.mjs"
    _write_subagent_stub_extension(subagent_ext, marker_file, grandchild_file, ignore_sigterm=ignore_sigterm)

    service, gateway = _build_offline_service(tmp_path, monkeypatch, subagent_ext=subagent_ext)
    recorded: list[dict] = []
    grandchild_pid: int | None = None
    try:
        project = "synthetic-cancel-project"
        demo = tmp_path / "demo"
        demo.mkdir()
        bound = study_contexts.upsert_context({
            "title": "Cancel tree smoke",
            "question": "Cancel test?",
            "data_source": {"path": str(demo), "database": "miiv_demo", "label": "MIMIC-IV Demo"},
        })
        monkeypatch.setattr(service, "_resolve_project_context", lambda **_: bound)
        service.project_store.bind(project, bound["id"])
        monkeypatch.setattr(service, "_latest_run_id", lambda *_, **__: None)
        monkeypatch.setattr("easyicu.webserver.pi_copilot.tools.require_copilot_data_clearance", lambda _: None)
        monkeypatch.setattr(registry, "_TOOL_MODULES", ("sandbox",))
        monkeypatch.setattr(guard, "guard_output", lambda payload, ctx: (payload, "passed"))
        monkeypatch.setattr(cancel, "DEFAULT_GRACE_SECONDS", 0.5)

        study = workspace.EngineWorkspace(service.workspace_root, project, bound["id"])
        config.save_config(study.settings_file, config.EngineConfig(engine="pi"))
        session_id = service.create_session(project_id=project, external_llm_opt_in=True)["session"]["session_id"]
        service.authorize_data_source(session_id, project_id=project, action="reuse_project_source")

        turn = service.send_message(session_id, project_id=project, message="Run subagent and sandbox for the ICU cohort.", message_origin="typed")
        job_id = turn["job_id"]
        job = jobs.MANAGER.get(job_id)
        assert job is not None
        run_ws = study.settings_file.parent / "runs" / job_id

        # Wait until BOTH subagent (with grandchild) AND sandbox PIDs are recorded and running.
        start_deadline = time.monotonic() + 20
        while time.monotonic() < start_deadline:
            recorded = cancel.recorded_processes(run_ws)
            kinds = {row["kind"] for row in recorded}
            if {"subagent", "sandbox"} <= kinds and marker_file.is_file() and grandchild_file.is_file():
                break
            time.sleep(0.05)

        kinds = {row["kind"] for row in recorded}
        assert {"subagent", "sandbox"} <= kinds, f"Missing recorded process kinds: {recorded}"
        grandchild_pid = int(grandchild_file.read_text(encoding="utf-8").strip())
        assert _pid_alive(grandchild_pid), "Expected subagent grandchild to be alive before cancel"
        for row in recorded:
            assert row["pgid"] == row["pid"] and row["pgid"] != os.getpgrp()

        # Cancel through the real Jobs HTTP API.
        app = FastAPI()
        app.include_router(job_routes.lifecycle_router)
        client = TestClient(app)
        t_cancel = time.monotonic()
        resp = client.post(f"/api/jobs/{job_id}/cancel", json={"reason": "test_cancel_tree"})
        assert resp.status_code == 200
        assert resp.json()["cancel_request_accepted"] is True

        # Assert every recorded PID + grandchild exits and job status becomes cancelled within 10 s.
        cancel_deadline = t_cancel + 10.0
        while time.monotonic() < cancel_deadline:
            all_recorded = cancel.recorded_processes(run_ws)
            pids_done = all(not _pid_alive(r["pid"]) and not _pgid_alive(r["pgid"]) for r in all_recorded)
            if job.status == "cancelled" and pids_done and not _pid_alive(grandchild_pid):
                break
            time.sleep(0.05)

        elapsed = time.monotonic() - t_cancel
        all_recorded = cancel.recorded_processes(run_ws)
        assert job.status == "cancelled", f"Job did not reach cancelled (status={job.status}, dt={elapsed:.2f}s)"
        for r in all_recorded:
            assert not _pid_alive(r["pid"]), f"Recorded {r['kind']} pid {r['pid']} still alive after {elapsed:.2f}s"
            assert not _pgid_alive(r["pgid"]), f"Recorded {r['kind']} pgid {r['pgid']} still alive after {elapsed:.2f}s"
        assert not _pid_alive(grandchild_pid), f"Subagent grandchild {grandchild_pid} still alive after {elapsed:.2f}s"
        assert elapsed <= 10.0
        receipt = json.loads((run_ws / "receipts/run_receipt.json").read_text(encoding="utf-8"))
        assert receipt["status"] == "cancelled"
    finally:
        # Clean up only PIDs we recorded if an assertion failed (e.g. during mutation tests).
        for r in recorded:
            try:
                os.killpg(r["pgid"], signal.SIGKILL)
            except OSError:
                pass
        if grandchild_pid is not None:
            try:
                os.kill(grandchild_pid, signal.SIGKILL)
            except OSError:
                pass
        proc = gateway._process
        if proc and proc.poll() is None and proc.stdin is not None:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        service.close()


def test_cancel_run_requires_group_kill_and_sigkill_escalation(tmp_path: Path) -> None:
    """Direct proof on cancel_run: kills a SIGTERM-ignoring leader AND its grandchild in the same process group."""
    gc_file = tmp_path / "gc.pid"
    child_code = (
        "import pathlib, signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "gc = subprocess.Popen([sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
        f"pathlib.Path({str(gc_file)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", child_code], start_new_session=True)
    gc_pid: int | None = None
    try:
        deadline = time.monotonic() + 5.0
        while not gc_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert gc_file.is_file()
        gc_pid = int(gc_file.read_text(encoding="utf-8").strip())
        assert cancel.record_process(tmp_path, proc.pid, proc.pid, kind="subagent")
        assert _pid_alive(proc.pid) and _pid_alive(gc_pid)

        t0 = time.monotonic()
        cancel.cancel_run(tmp_path, grace_seconds=0.3)
        proc.wait(timeout=3.0)
        end_deadline = t0 + 3.0
        # The killed grandchild stays a group member (zombie) until its new parent reaps it, and killpg(pgid, 0)
        # still sees zombies, so poll the group to the same deadline instead of sampling it once.
        while (_pid_alive(gc_pid) or _pgid_alive(proc.pid)) and time.monotonic() < end_deadline:
            time.sleep(0.02)
        assert not _pid_alive(proc.pid)
        assert not _pid_alive(gc_pid)
        assert not _pgid_alive(proc.pid)
    finally:
        cancel.clear_run(tmp_path)
        for p in (proc.pid, gc_pid):
            if p:
                try:
                    os.kill(p, signal.SIGKILL)
                except OSError:
                    pass
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        if proc.poll() is None:
            proc.wait(timeout=2)
