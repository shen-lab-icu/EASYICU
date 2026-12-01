import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import BaseModel, ConfigDict

from easyicu.pi_engine.contracts import ToolResult, ToolSpec
from easyicu.webserver import jobs, study_contexts
from easyicu.webserver.pi_copilot.contracts import PiCopilotError
from easyicu.webserver.pi_copilot.gateway import PiGatewayClient
from easyicu.webserver.pi_copilot.service import PiCopilotService

_APP = Path(__file__).resolve().parents[2] / "src/easyicu/webserver/pi_copilot/node_app"
_PINNED_DEPS = (
    Path.home() / "easyicu_dev9/m1/code_b1a43dbee/src/easyicu/webserver/pi_copilot/node_app/node_modules"
)


class Measure(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool


@pytest.fixture
def offline_sidecar(tmp_path, monkeypatch):
    dependencies = Path(os.environ.get("PM4_PI_NODE_MODULES", str(_PINNED_DEPS)))
    if not dependencies.is_dir() or not shutil.which("node"):
        pytest.skip("The locally installed pinned Pi runtime is required.")
    app = tmp_path / "node_app"
    shutil.copytree(_APP, app, ignore=shutil.ignore_patterns("node_modules"))
    (app / "node_modules").symlink_to(dependencies, target_is_directory=True)
    shutil.copyfile(_APP.parent / "tool_catalog.json", tmp_path / "tool_catalog.json")
    (app / "shared").mkdir()
    shutil.copyfile(
        _APP.parents[1] / "static/js/screens-guided-pi-research-draft.js",
        app / "shared/screens-guided-pi-research-draft.cjs",
    )
    fixture = app / "src/model-fixture.mjs"
    fixture.write_text(
        """
        import { readFileSync, writeFileSync } from "node:fs";
        import { setTimeout as wait } from "node:timers/promises";

let hostedDigest;
function questionnaireResponse(body, prompt) {
  const receipt = new URL("./ambient.json", import.meta.url).pathname;
  const ambient = {
    EASYICU_RUN_RECEIPT_PATH: prompt.includes("ambient_workspace") ? undefined : receipt,
    EASYICU_WORKSPACE: new URL(".", import.meta.url).pathname,
    EASYICU_BOUND_DATABASES: "eicu",
  };
  const last = body.messages.at(-1);
  const freeze = prompt.includes("hosted freeze") && last.role === "user";
  if (prompt.includes("review route") && last.tool_call_id === "call_freeze") {
    const result = JSON.parse(last.content);
    if (result.error_code === "review_cancelled") {
      const chunk = {id: "synthetic", object: "chat.completion.chunk", created: 1, model: body.model,
        choices: [{index: 0, delta: {content: "Synthetic review cancelled."}, finish_reason: "stop"}]};
      return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`,
        {headers: {"Content-Type": "text/event-stream"}});
    }
    if (result.status !== "ok" || !result.data?.plan_digest || body.model !== "synthetic"
        || !body.messages.at(-2).tool_calls?.some(call => call.id === last.tool_call_id)) {
      throw new Error("Review did not return the confirmed result to the original call.");
    }
  }
  const frozen = last.tool_call_id === "call_freeze" && JSON.parse(last.content).data;
  if (frozen) hostedDigest = frozen.plan_digest ?? frozen.sha256;
  const followup = last.role === "tool" && !frozen;
  for (const [key, value] of Object.entries(ambient)) {
    if (followup && process.env[key] !== value) throw new Error("Questionnaire environment leaked.");
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
  if (followup) writeFileSync(new URL("./env-restored", import.meta.url), "ok");
  const untracked = prompt.includes("ambient_") || prompt.includes("hosted");
  const id = untracked ? "deliverables" : "databases";
  const value = untracked ? "figure" : prompt.includes("authorized") ? "eicu_demo" : "eicu";
  const args = {confirm_point: untracked ? "export" : "data_source",
    questions: [{id, prompt: "Choose an option.", recommended: value, options: [{value, label: value}]}]};
  if (hostedDigest) args.payload = {plan_digest: hostedDigest};
  const delta = followup ? {content: "Synthetic confirmation turn ended."} : {role: "assistant",
    tool_calls: [{index: 0, id: freeze ? "call_freeze" : "call_questionnaire", type: "function",
      function: freeze ? {name: "pe_spec_freeze", arguments: readFileSync(new URL("./freeze.json", import.meta.url), "utf8")}
        : {name: "questionnaire", arguments: JSON.stringify(args)}}]};
  const chunk = {id: "synthetic", object: "chat.completion.chunk", created: 1, model: body.model,
    choices: [{index: 0, delta, finish_reason: followup ? "stop" : "tool_calls"}]};
  return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`,
    {headers: {"Content-Type": "text/event-stream"}});
}

globalThis.fetch = async (input, init) => {
          const url = typeof input === "string" || input instanceof URL ? String(input) : input.url;
          if (url !== "http://127.0.0.1:1/v1/chat/completions") throw new Error("Unexpected model endpoint");
          const body = JSON.parse(init?.body ?? await input.text());
  const userText = JSON.stringify(body.messages.findLast(message => message.role === "user")?.content);
  if (userText.includes("Synthetic questionnaire")) return questionnaireResponse(body, userText);
          const system = body.messages.find(message => message.role === "system")?.content;
          if (typeof system !== "string" || !system.includes("Follow fixture skill.")
              || system.includes("Disabled fixture skill.") || system.includes("easyicu_run")
              || !system.includes("pe_results_write_manuscript")
              || !system.includes("pe_export_package")) throw new Error("Unexpected PI system prompt");
          const prompt = JSON.stringify(body.messages.findLast(message => message.role === "user")?.content);
          const cancelling = prompt.includes("cancellation fixture");
          const newRun = cancelling || prompt.includes("without the measure tool");
          const unconfirmed = prompt.includes("before selecting a source");
          const names = body.tools?.map(tool => tool.function.name).sort().join() ?? "";
          if (names !== (newRun ? "questionnaire" : "pe_data_measure,questionnaire")) {
            throw new Error("Unexpected PI tool catalog");
          }
          if (cancelling) {
            const signal = init?.signal ?? input.signal;
            const marker = new URL("./cancellable", import.meta.url);
            writeFileSync(marker, "waiting");
            try {
              await wait(5000, null, { signal });
            } catch (error) {
              writeFileSync(marker, "aborted");
              throw error;
            }
          }
          const last = body.messages.at(-1);
          const result = last.role === "tool" && JSON.parse(last.content);
          if (result && (unconfirmed
            ? result.error_code !== "pi_session_data_source_confirmation_required"
            : result.data.n !== 20)) throw new Error("Unexpected guarded result");
          const delta = result || newRun ? { content: "Synthetic research turn finished." } : {
            role: "assistant", tool_calls: [{
              index: 0, id: "call_synthetic", type: "function",
              function: { name: "pe_data_measure", arguments: '{"enabled":true}' },
            }],
          };
          const finish_reason = result || newRun ? "stop" : "tool_calls";
          const chunk = {
            id: "synthetic", object: "chat.completion.chunk", created: 1, model: body.model,
            choices: [{ index: 0, delta, finish_reason }],
          };
          const events = `data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`;
          return new Response(events, {headers: {"Content-Type": "text/event-stream"}});
        };
        """,
        encoding="utf-8",
    )
    entry = app / "src/main.mjs"
    entry.write_text('import "./model-fixture.mjs";\n' + entry.read_text(encoding="utf-8"), encoding="utf-8")

    gateway = PiGatewayClient(
        app_dir=app, session_dir=tmp_path / "sessions", cwd=tmp_path / "workspace",
        environ={
            "PATH": str(Path(shutil.which("node")).parent),
            "TMPDIR": str(tmp_path),
            "EASYICU_PI_API_KEY": "offline-fixture-key",
            "EASYICU_PI_PROVIDER": "easyicu-local",
            "EASYICU_PI_BASE_URL": "http://127.0.0.1:1/v1",
            "EASYICU_PI_MODEL": "synthetic",
            "EASYICU_PI_API": "openai-completions",
        },
    )
    monkeypatch.setattr(gateway, "_runtime_integrity_status", lambda **_: True)
    installation_status = gateway.installation_status
    monkeypatch.setattr(gateway, "installation_status", lambda: {
        **installation_status(), "provider_connection_verified": True,
    })
    service = PiCopilotService(gateway=gateway, store_path=tmp_path / "copilot.json")
    monkeypatch.setattr(service, "_provider_gate", lambda **_: {})
    try:
        yield service
    finally:
        process = gateway._process
        if process and process.poll() is None and process.stdin is not None:
            process.stdin.close()
            process.wait(timeout=5)
        service.close()


def _send_and_wait(service, session_id, project, message):
    turn = service.send_message(session_id, project_id=project, message=message, message_origin="typed")
    job = jobs.MANAGER.get(turn["job_id"])
    deadline = time.monotonic() + 30
    while job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert job.status == "done"
    return turn["job_id"]


def test_hosted_freeze_authorizes_only_its_turn(offline_sidecar, tmp_path):
    from easyicu.pi_engine.contracts import EngineConfig
    from easyicu.research_agent.canonical_json import canonical_sha256, sha256_file
    from tests.support.native_demo_export import _native_demo
    from tools.pi_engine.stub_model_pi import build_rounds

    service, project, db = offline_sidecar, "synthetic-export", "eicu_demo"
    demo, _ = _native_demo(tmp_path / "demo")
    context = {"title": project, "data_source": {"path": str(demo), "database": db}}
    service.project_store.bind(project, study_contexts.upsert_context(context)["id"])
    service.set_engine_config(project, EngineConfig(engine="pi"))
    (_, spec), _ = build_rounds({"pe_spec_freeze", "pe_methods_logistic"})
    (tmp_path / "node_app/src/freeze.json").write_text(json.dumps(spec))
    opts = {"project_id": project, "external_llm_opt_in": True}
    first, other = (service.create_session(**opts)["session"] for _ in range(2))
    sid, prefix = first["session_id"], "Synthetic questionnaire hosted"
    action = "reuse_project_source"
    service.authorize_data_source(sid, project_id=project, action=action)
    run = _send_and_wait(service, sid, project, f"{prefix} freeze")
    root, receipt = service.engine_run_resource(run)
    sha256 = sha256_file(root / "results/specs" / f"{spec['idea_id']}.json")
    digest = canonical_sha256([run, [["database", db], ["format", "auto"]], sha256])
    assert [c["payload"]["plan_digest"] for c in receipt["confirmations"]] == [digest]
    for target in (sid, other["session_id"]):
        run = _send_and_wait(service, target, project, f"{prefix} reuse")
        assert not service.engine_run_resource(run)[1].get("confirmations")


def test_pi_copilot_turn_uses_the_python_catalog_and_records_a_guarded_call(
    offline_sidecar, monkeypatch, tmp_path,
):
    from easyicu.pi_engine import config, guard, registry, workspace

    from tests.support.native_demo_export import _native_demo

    service = offline_sidecar
    project = "synthetic-project"
    demo, _ = _native_demo(tmp_path / "demo")
    bound = study_contexts.upsert_context({
        "title": "Synthetic routing smoke", "question": "How common is the measured event?",
        "data_source": {"path": str(demo), "database": "eicu_demo", "label": "eICU Demo"},
    })
    monkeypatch.setattr(service, "_resolve_project_context", lambda **_: bound)
    service.project_store.bind(project, bound["id"])
    monkeypatch.setattr(service, "_latest_run_id", lambda *_, **__: None)

    skill_dir = tmp_path / "skills"
    skill_dir.mkdir()
    (skill_dir / "included.md").write_text("Follow fixture skill.", encoding="utf-8")
    (skill_dir / "removed.md").write_text(
        "---\nname: disabled\n---\nDisabled fixture skill.", encoding="utf-8",
    )
    monkeypatch.setattr(config, "_SKILLS_DIR", skill_dir, raising=False)

    calls = []

    def run(params, ctx):
        calls.append((params.enabled, ctx.source["database"], ctx.source["path"]))
        return ToolResult(status="ok", summary="Measured synthetic totals.", data={"n": 20})

    module_name = "easyicu.pi_engine.tools_data"
    module = ModuleType(module_name)
    module.TOOLS = (
        ToolSpec("pe_data_measure", "data", "Measure.", Measure, run),
        ToolSpec("pe_concepts_measure", "concepts", "Measure concepts.", Measure, run),
    )
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(registry, "_TOOL_MODULES", ("tools_data",))
    monkeypatch.setattr(guard, "guard_output", lambda payload, ctx: (payload, "redacted"))

    study = workspace.EngineWorkspace(service.workspace_root, project, bound["id"])
    selection = config.EngineConfig(
        engine="pi", raw_tables_mode=True, disabled_skills=("disabled",), disabled_tools=("subagent",),
    )
    config.save_config(study.settings_file, selection)
    session = service.create_session(project_id=project, external_llm_opt_in=True)["session"]
    session_id = session["session_id"]
    assert service.gateway.request("session.state", {"session_id": session_id})["enabled_tools"] == ["pe_data_measure"]
    unconfirmed_id = _send_and_wait(service, session_id, project, "Probe the tool before selecting a source.")
    assert not calls
    receipts_dir = study.settings_file.parent / "runs"
    blocked = json.loads((receipts_dir / unconfirmed_id / "receipts/run_receipt.json").read_bytes())
    assert blocked["tools_called"][0]["guard_status"] == "blocked"
    assert blocked["status"] == "failed"
    service.authorize_data_source(session_id, project_id=project, action="reuse_project_source")

    run_id = _send_and_wait(service, session_id, project, "Run the synthetic study using the confirmed demo.")
    assert calls == [(True, "eicu_demo", str(demo))]
    receipt_path = receipts_dir / run_id / "receipts/run_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert [(row["tool"], row["guard_status"]) for row in receipt["tools_called"]] == [
        ("pe_data_measure", "redacted"),
    ]
    assert receipt["model"]["id"] == "synthetic"
    assert receipt["status"] == "done"

    turn_id = _send_and_wait(service, session_id, project, "Synthetic questionnaire authorized")
    confirmations = json.loads((receipts_dir / turn_id / "receipts/run_receipt.json").read_bytes())
    assert [entry["payload"] for entry in confirmations["confirmations"]] == [{"databases": ["eicu_demo"]}]

    service.set_engine_config(project, selection.model_copy(update={"disabled_tools": ("pe_data_measure", "subagent")}))
    _send_and_wait(service, session_id, project, "Continue the study without the measure tool.")
    assert service.gateway.request("session.state", {"session_id": session_id})["enabled_tools"] == []

    turn = service.send_message(
        session_id, project_id=project, message="Wait for the cancellation fixture.",
        message_origin="typed",
    )
    job = jobs.MANAGER.get(turn["job_id"])
    marker = tmp_path / "node_app/src/cancellable"
    deadline = time.monotonic() + 15
    while not marker.is_file() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert marker.is_file()
    assert job.request_cancel()
    deadline = time.monotonic() + 15
    while job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert job.status == "cancelled"
    assert marker.read_text(encoding="utf-8") == "aborted"
    cancelled = json.loads((receipts_dir / job.id / "receipts/run_receipt.json").read_bytes())
    assert cancelled["status"] == "cancelled"


@pytest.mark.parametrize("case", ["prompt", "regenerate", "missing_roots", "unbound", "mismatch", "ambient_receipt", "ambient_workspace"])
def test_questionnaire_turn_bindings(offline_sidecar, tmp_path, case):
    gateway = offline_sidecar.gateway
    ext_dir = _APP.parents[2] / "pi_engine/extensions"
    exts = [str(ext_dir / "guard_hook.ts"), str(ext_dir / "confirm_points.ts")]
    gateway.request("session.create", {"session_id": "synth", "pi_engine": {"tools": [], "skills": [], "extensions": exts}})
    receipt = tmp_path / "run_receipt.json"
    params = {"session_id": "synth", "message": f"Synthetic questionnaire {case}",
              "run_id": "synthetic-run", "run_workspace": str(tmp_path),
              "guard_log_path": str(tmp_path / "guard.jsonl"), "guard_data_root": ""}
    if not case.startswith("ambient_"):
        params["run_receipt_path"] = str(receipt)
    if case in {"prompt", "regenerate", "missing_roots", "mismatch"}:
        params["bound_db"] = "miiv_demo" if case == "mismatch" else "eicu"
    fixture_dir = tmp_path / "node_app/src"
    restored = fixture_dir / "env-restored"
    if case in {"regenerate", "missing_roots"}:
        first = tmp_path / "original.json"
        state = gateway.request("session.prompt", {**params, "run_receipt_path": str(first)})
        params["user_entry_id"] = next(row["entry_id"] for row in state["transcript"] if row["role"] == "user")
        if case == "missing_roots":
            incomplete = {k: v for k, v in params.items() if k not in {"guard_data_root", "user_entry_id"}}
            for method in ("prompt", "regenerate"):
                if method == "regenerate":
                    incomplete["user_entry_id"] = params["user_entry_id"]
                with pytest.raises(PiCopilotError) as exc:
                    gateway.request(f"session.{method}", incomplete)
                assert exc.value.code == f"pi_{method}_invalid"
            assert gateway.request("session.state", {"session_id": "synth"})["transcript"] == state["transcript"]
            assert not receipt.exists()
        restored.unlink()
        gateway.request("session.regenerate", params)
        assert len(json.loads(first.read_bytes())["confirmations"]) == 1
    else:
        gateway.request("session.prompt", params)
    assert restored.is_file()
    assert not (fixture_dir / "ambient.json").exists()
    assert not (fixture_dir / "receipts/run_receipt.json").exists()
    if case in {"prompt", "regenerate", "missing_roots"}:
        (confirmation,) = json.loads(receipt.read_bytes())["confirmations"]
        assert (confirmation["auto_accepted"], confirmation["payload"]) == (True, {"databases": ["eicu"]})
    else:
        assert not receipt.exists()


@pytest.mark.parametrize("action", [
    "confirm", "edit", "cancel", "expired", "tampered", "park_failure",
    "receipt_tampered", "journal_added",
])
def test_hosted_freeze_review_route(offline_sidecar, tmp_path, monkeypatch, action):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from easyicu.pi_engine.contracts import EngineConfig
    from easyicu.pi_engine import review_checkpoint as review
    from easyicu.pi_engine.receipts import RECEIPT_FILE, _ANALYSIS_FILE
    from easyicu.official_demo_sources import SOURCES
    from easyicu.research_agent.canonical_json import canonical_sha256, sha256_file
    from easyicu.webserver.routes import pi_copilot
    from tests.support.native_demo_export import _native_demo
    service, project = offline_sidecar, "synthetic-review-route"
    demo, manifest = _native_demo(tmp_path / "demo")
    (demo / "patient.csv").write_text("patientunitstayid,uniquepid,age\n1,1,40\n2,2,60\n")
    raw = demo / "patient.csv"
    manifest["exported_files"] = [{"file": raw.name, "sha256": sha256_file(raw), "bytes": raw.stat().st_size}]
    (demo / "_manifest.json").write_text(json.dumps(manifest))
    if action == "park_failure":
        monkeypatch.setattr(review, "save_provider_context", lambda *_: None)
    source = next(item for item in SOURCES if item.database == "eicu_demo")
    monkeypatch.setattr("easyicu.pi_engine.tools_data.verified_public_demo_raw", lambda path: source if path == demo else None)
    service.project_store.bind(project, study_contexts.upsert_context({
        "title": project, "data_source": {"path": str(demo), "database": "eicu_demo"},
    })["id"])
    service.set_engine_config(project, EngineConfig(engine="pi"))
    spec = {
        "idea_id": "synthetic_review", "discovery_db": "eicu", "population": {"age_min": 40},
        "outcome": {"key": "age"}, "kind": "descriptive", "covariates": [], "question": "Synthetic cohort age",
        "method": {"tool": "pe_methods_describe", "arguments": {
            "table_path": "tables/synthetic_review.parquet",
            "model": {"group_by": "age", "group_levels": [40, 60], "variables": [{"column": "age"}]},
        }},
    }
    session = service.create_session(project_id=project, external_llm_opt_in=True)["session"]
    sid = session["session_id"]
    service.authorize_data_source(sid, project_id=project, action="reuse_project_source")
    (tmp_path / "node_app/src/freeze.json").write_text(json.dumps(spec))
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: service)
    with TestClient(FastAPI(routes=pi_copilot.router.routes)) as client:
        response = client.post(f"/api/copilot/pi/sessions/{sid}/message", json={
            "project_id": project, "message": "Synthetic questionnaire hosted freeze review route", "message_origin": "typed",
        })
        assert response.is_success
        job_id = response.json()["job_id"]
        job = jobs.MANAGER.get(job_id)
        _wait_for(lambda: job.status != "running" or any(
            row["run_id"] == job_id and row["status"] == "paused"
            for row in service.list_engine_runs(project)
        ))
        work, receipt = service.engine_run_resource(job_id)
        spec_path = work / "results/specs" / f"{spec['idea_id']}.json"
        if action == "park_failure":
            assert not spec_path.exists() and receipt["status"] != "paused"
            assert review.pending(work.parent / ".private" / work.name) is None
            return
        assert job.status == "running", job.error
        assert receipt["status"] == "paused"
        assert not spec_path.exists()
        url = f"/api/copilot/pi/engine-runs/{job_id}/review?project_id={project}"
        card = client.get(url).json()
        assert card["kind"] == "cohort"
        headers = {"Origin": "http://testserver"}
        assert client.post(url, json={"action": "reopen"}, headers=headers).json() == card
        decision = {"action": "confirm", "digest": card["digest"]}
        assert client.post(url, json=decision).status_code == 403
        assert client.post(url.replace(project, "other-project"), json=decision, headers=headers).json() == {"error_code": review.REFUSED}
        assert client.post(url, json={}, headers=headers).json() == {"error_code": review.REFUSED}
        folder = work.parent / ".private" / work.name
        saved = folder / review.PROVIDER_CONTEXT
        assert saved.stat().st_mode & 0o777 == 0o600
        context = json.loads(saved.read_text())
        assert context["tool_call_id"] == "call_freeze"
        assert context["messages"][-1]["role"] == "assistant"
        assert any(block.get("tool_call_id") == "call_freeze" for block in context["messages"][-1]["content"])
        refused = {"error_code": review.REFUSED}
        if action == "expired":
            expires = review.load(folder)["pending"]["expires"]
            monkeypatch.setattr(review, "time", lambda: expires)
        if action == "tampered":
            context.pop("digest")
            context["messages"].clear()
            saved.write_text(json.dumps(dict(context, digest=canonical_sha256(context))))
        if action == "receipt_tampered":
            (work / RECEIPT_FILE).write_text(
                json.dumps(receipt | {"model": {"id": "changed-synthetic"}})
            )
        if action == "journal_added":
            assert not (work / _ANALYSIS_FILE).exists()
            (work / _ANALYSIS_FILE).write_text('{"tables": {}, "analyses": []}')
        if action in {"expired", "tampered", "receipt_tampered", "journal_added"}:
            paths = (work / RECEIPT_FILE, work / _ANALYSIS_FILE, folder / review.STATE, saved)
            before = {path: path.read_bytes() for path in paths if path.exists()}
            assert client.post(url, json={"action": "reopen"}, headers=headers).json() == refused
            assert client.post(url, json=decision, headers=headers).json() == refused
            assert {path: path.read_bytes() for path in paths if path.exists()} == before
            assert job.status == "running" and not spec_path.exists()
            job.request_cancel()
            _wait_for(lambda: job.status != "running")
            return
        if action == "edit":
            assert client.post(url, json=decision | {
                "action": "edit", "changes": {"population": {"age_min": 50}},
            }, headers=headers).json() == {"error_code": review.REQUIRED}
            amended = client.get(url).json()
            assert amended["digest"] != card["digest"]
            assert client.post(url, json=decision, headers=headers).json() == refused
            decision["digest"] = amended["digest"]
            service.set_engine_config(project, EngineConfig(engine="pi", min_cell=20))
        if action == "cancel":
            decision["action"] = action
        assert client.post(url, json=decision, headers=headers).json() == {"error_code": None}
        _wait_for(lambda: job.status != "running")
        assert job.status == "done", job.error
        final = service.engine_run_resource(job_id)[1]
        assert (final["run_id"], final["started"], final["model"]) == (job_id, receipt["started"], receipt["model"])
        assert final["engine_config"] == receipt["engine_config"]
        assert [row["run_id"] for row in service.list_engine_runs(project)] == [job_id]
        assert client.post(url, json={"action": "reopen"}, headers=headers).json() == refused
        events, _ = job.events_since(0)
        streamed = "".join(event.get("event", {}).get("delta", "") for event in events)
        if action == "cancel":
            assert final["status"] == "cancelled" and not spec_path.exists()
            assert "Synthetic review cancelled." in streamed
        else:
            assert final["status"] == "done" and spec_path.is_file()
            assert json.loads(spec_path.read_text())["population"]["age_min"] == (50 if action == "edit" else 40)
            digest = canonical_sha256([job_id, [["database", "eicu_demo"], ["format", "auto"]], sha256_file(spec_path)])
            assert [c["payload"]["plan_digest"] for c in final["confirmations"]] == [digest]
            assert "Synthetic confirmation turn ended." in streamed


def _wait_for(condition):
    deadline = time.monotonic() + 30
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert condition()


@pytest.mark.parametrize("case", ["confirm", "cancel", "expired", "stale", "mismatch", "digest", "parallel", "lost", "corrupt", "empty", "export", "abort"])
def test_restart_exact_review_invocation(offline_sidecar, tmp_path, monkeypatch, case):
    from concurrent.futures import ThreadPoolExecutor
    from subprocess import Popen

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from test_m1c_results import COMPLETE_MANUSCRIPT

    from easyicu.pi_engine import cancel, review_checkpoint as review, tools_results
    from easyicu.pi_engine.contracts import EngineConfig
    from easyicu.pi_engine.receipts import dispatch_recorded
    from easyicu.pi_engine import registry
    from easyicu.research_agent.canonical_json import canonical_sha256
    from easyicu.webserver import settings
    from easyicu.webserver.app import _release_web_deployment_lease
    from easyicu.webserver.pi_copilot import service as copilot_service
    from easyicu.webserver.routes import pi_copilot

    tool = "pe_data_measure"
    attempts, host_outcomes, assistant_outcomes = [], [], []

    def measure(params, ctx):
        offered = review.offer(ctx, "cohort", tool, params.model_dump(), {}, {})
        if offered:
            return offered
        attempts.append(True)
        files = []
        if case == "export":
            name = "results/synthetic.json"
            marker = ctx.workspace / name
            marker.parent.mkdir(exist_ok=True)
            marker.write_text('{"n": 20}', encoding="utf-8")
            files = [name]
        return ToolResult(status="ok", summary="Synthetic measurement accepted.", files=files)

    module = ModuleType("easyicu.pi_engine.tools_x298_fixture")
    module.TOOLS = (ToolSpec(tool, "data", "Measure synthetic input.", Measure, measure),)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    modules = ("tools_x298_fixture", "tools_results") if case == "export" else ("tools_x298_fixture",)
    monkeypatch.setattr(registry, "_TOOL_MODULES", modules)

    def execute(name, arguments, context):
        run = context.pi_engine_receipt.run
        if name == "pe_export_package":
            assert dispatch_recorded("pe_results_record", {"question": "Synthetic cohort", "database": "eicu"}, run)["status"] == "ok"
            manuscript = run.workspace / "manuscript"
            manuscript.mkdir(exist_ok=True)
            (manuscript / "manuscript.md").write_text(COMPLETE_MANUSCRIPT)
            (manuscript / "manuscript.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
            (manuscript / "references.bib").write_text("")
        result = dispatch_recorded(name, arguments, run)
        host_outcomes.append(result.get("error_code"))
        return result

    fixture = tmp_path / "node_app/src/model-fixture.mjs"
    fixture.write_text(
        r"""
import { appendFileSync, writeFileSync } from "node:fs";
import { setTimeout as wait } from "node:timers/promises";
globalThis.fetch = async (input, init) => {
  const url = typeof input === "string" || input instanceof URL ? String(input) : input.url;
  if (url !== "http://127.0.0.1:1/v1/chat/completions") throw new Error("Unconfigured fixture endpoint.");
  const body = JSON.parse(init?.body ?? await input.text());
  const last = body.messages.at(-1);
  const resumed = last.role === "tool";
  appendFileSync(new URL("./calls.txt", import.meta.url), resumed ? "resume\n" : "initial\n");
  const accepted = resumed && (CANCEL ? JSON.parse(last.content).error_code === "review_cancelled"
                                     : JSON.parse(last.content).status === "ok");
  const exporting = resumed && EXPORT && last.tool_call_id === "fixture_call";
  const exported = resumed && EXPORT && last.tool_call_id === "fixture_export";
  if (resumed && ((!exported && last.tool_call_id !== "fixture_call") || !accepted
      || body.messages.at(-2)?.tool_calls?.[0]?.id !== last.tool_call_id
      || body.messages.filter(message => message.role === "user").length !== 1
      || body.model !== "synthetic")) throw new Error("Continuation diverged.");
  if (resumed && LOST) throw new Error("Synthetic response lost.");
  if (resumed && ABORT) {
    const marker = new URL("./provider-waiting", import.meta.url);
    writeFileSync(marker, "waiting");
    await wait(7000, null, { signal: init?.signal ?? input.signal });
  }
  const call = { index: 0, id: "fixture_call", type: "function",
    function: { name: "pe_data_measure", arguments: '{"enabled":true}' } };
  const delta = exporting ? {role: "assistant", tool_calls: [{...call, id: "fixture_export",
      function: {name: "pe_export_package", arguments: "{}"}}]}
    : resumed ? { content: "Exact synthetic continuation." } : {
    role: "assistant", tool_calls: PARALLEL ? [call, {...call, id: "fixture_sibling", index: 1}] : [call],
  };
  const chunk = { id: "fixture", object: "chat.completion.chunk", created: 1, model: body.model,
    choices: [{ index: 0, delta, finish_reason: resumed && !exporting ? "stop" : "tool_calls" }] };
  return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`,
    {headers: {"Content-Type": "text/event-stream"}});
};
""".replace("PARALLEL", json.dumps(case == "parallel")).replace("LOST", json.dumps(case == "lost"))
        .replace("CANCEL", json.dumps(case == "cancel"))
        .replace("EXPORT", json.dumps(case == "export")).replace("ABORT", json.dumps(case == "abort")),
        encoding="utf-8",
    )
    old, gateway = offline_sidecar, offline_sidecar.gateway
    load_settings = settings.load_settings
    monkeypatch.setattr(settings, "load_settings", lambda: load_settings() | {"copilot_enabled": True})
    monkeypatch.setattr(gateway, "_tool_executor", execute)
    request = gateway.request

    def observe_old_worker(method, *args, **kwargs):
        try:
            state = request(method, *args, **kwargs)
            if method == "session.prompt":
                assistant_outcomes.extend(row.get("error_code") for row in state["transcript"] if row["role"] == "assistant")
            return state
        except (PiCopilotError, OSError) as error:
            if method == "session.prompt":
                assistant_outcomes.append(getattr(error, "code", type(error).__name__))
            raise

    monkeypatch.setattr(gateway, "request", observe_old_worker)
    monkeypatch.setattr(copilot_service, "_SERVICE", old)
    monkeypatch.setattr(jobs, "MANAGER", jobs.JobManager())
    project = "synthetic-recovery"
    study = study_contexts.upsert_context({"title": project})["id"]
    old.project_store.bind(project, study)
    old.set_engine_config(project, EngineConfig(engine="pi", disabled_tools=("subagent", "questionnaire")))
    sid = old.create_session(project_id=project, external_llm_opt_in=True)["session"]["session_id"]
    monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: old)
    headers = {"Origin": "http://testserver"}
    with TestClient(FastAPI(routes=pi_copilot.router.routes)) as client:
        response = client.post(f"/api/copilot/pi/sessions/{sid}/message", json={
            "project_id": project, "message": "Synthetic ICU cohort review continuation.", "message_origin": "typed",
        })
        assert response.is_success
        job_id = response.json()["job_id"]
        job = jobs.MANAGER.get(job_id)
        try:
            _wait_for(lambda: job_id in old._engine_reviews or job.status != "running")
            assert job_id in old._engine_reviews, (host_outcomes, assistant_outcomes, job.status)
            url = f"/api/copilot/pi/engine-runs/{job_id}/review?project_id={project}"
            card = client.get(url).json()
            assert card["kind"] == "cohort"
            run = old._engine_reviews[job_id][0].run
            _release_web_deployment_lease()
            _wait_for(lambda: job.status != "running")
            fresh_gateway = PiGatewayClient(
                app_dir=gateway.app_dir, session_dir=gateway.session_dir, cwd=gateway.cwd,
                environ=gateway.environ, tool_executor=execute,
            )
            monkeypatch.setattr(fresh_gateway, "_runtime_integrity_status", lambda **_: True)
            fresh = PiCopilotService(gateway=fresh_gateway, store_path=old.store_path)
            monkeypatch.setattr(pi_copilot, "get_pi_copilot_service", lambda: fresh)
            try:
                folder = run.private_dir
                if case == "expired":
                    expiry = review.load(folder)["pending"]["expires"]
                    monkeypatch.setattr(review, "time", lambda: expiry)
                if case == "stale":
                    record = fresh._get_record(sid)
                    record.last_message_job_id = "superseding-fixture"
                    fresh._save_record(record)
                if case in {"corrupt", "mismatch", "digest"}:
                    path = folder / review.PROVIDER_CONTEXT
                    if case == "corrupt":
                        path.write_text("{", encoding="utf-8")
                    else:
                        saved = review.load_provider_context(folder)
                        messages, call_id = saved["messages"], saved["tool_call_id"]
                        if case == "digest":
                            messages[0]["review_binding"]["digest"] = "0" * 64
                        else:
                            call_id = "other_fixture_call"
                        review.save_provider_context(folder, messages, call_id)
                decision = {"action": "cancel" if case == "cancel" else "confirm", "digest": card["digest"]}
                def post(payload):
                    return client.post(url, json=payload, headers=headers).json()
                if case == "empty":
                    path = folder / review.PROVIDER_CONTEXT
                    saved = {"messages": [], "tool_call_id": "fixture_call"}
                    path.write_text(json.dumps(dict(saved, digest=canonical_sha256(saved))))
                    assert client.get(url).json() == {"error_code": "pi_review_resume_mismatch"}
                    assert not attempts
                    return
                if case in {"export", "abort"}:
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        resumed = pool.submit(post, decision)
                        if case == "export":
                            _wait_for(lambda: job_id in fresh._engine_reviews or resumed.done())
                            export = client.get(url).json()
                            assert export["kind"] == "export"
                            assert not (run.workspace / tools_results._EXPORT_RECEIPT).exists()
                            assert post({"action": "confirm", "digest": export["digest"]}) == {"error_code": None}
                            assert (run.workspace / tools_results._EXPORT_RECEIPT).is_file()
                        else:
                            _wait_for(fixture.with_name("provider-waiting").is_file)
                            with Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True) as child:
                                try:
                                    assert cancel.record_process(run.workspace, child.pid, child.pid)
                                    endpoint = f"/api/copilot/pi/sessions/{sid}/abort"
                                    payload = {"project_id": project, "message_job_id": job_id}
                                    assert client.post(endpoint, json=payload | {"message_job_id": "wrong-job"}).status_code == 409
                                    aborted = client.post(endpoint, json=payload).json()
                                    assert aborted["cancel_requested"] and aborted["pi_aborted"]
                                    child.wait(timeout=5)
                                finally:
                                    if child.poll() is None:
                                        child.terminate()
                        assert resumed.result(timeout=10) == {"error_code": None}
                    assert fresh._get_record(sid).last_turn_status == ("done" if case == "export" else "cancelled")
                    return
                if case in {"confirm", "cancel", "lost"}:
                    assert client.get(url).json() == card
                    for invalid in ({}, {"action": "confirm"}, decision | {"digest": ""}, decision | {"changes": {}}, decision | {"action": "edit"}):
                        assert post(invalid) == {"error_code": review.REFUSED}
                    assert not attempts
                expected = {
                    "confirm": None, "cancel": None, "expired": "pi_review_resume_expired",
                    "stale": "pi_review_resume_stale", "mismatch": "pi_review_resume_mismatch",
                    "parallel": "pi_review_resume_uncertain", "lost": "pi_review_resume_uncertain",
                    "corrupt": "pi_review_resume_mismatch", "digest": "pi_review_resume_mismatch",
                }[case]
                assert post(decision)["error_code"] == expected
                repeat = review.REFUSED if case in {"confirm", "cancel"} else expected
                assert post(decision)["error_code"] == repeat
                assert len(attempts) == int(case in {"confirm", "lost"})
                calls = fixture.with_name("calls.txt").read_text().splitlines()
                assert calls == ["initial"] + (["resume"] if case in {"confirm", "cancel", "lost"} else [])
                if case in {"confirm", "cancel"}:
                    state = fresh.gateway.request("session.state", {"session_id": sid})
                    assert any(part.get("text") == "Exact synthetic continuation."
                               for part in state["transcript"][-1]["content"])
                    assert fresh._get_record(sid).last_turn_status == ("cancelled" if case == "cancel" else "done")
            finally:
                fresh.close()
        finally:
            old.close()
            _wait_for(lambda: job.status in {"done", "failed", "cancelled"})
