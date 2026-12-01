"""Tests for X166: hosted PI guard hook digest/registration and per-run guard bindings."""
from __future__ import annotations
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import pytest
from easyicu.pi_engine import hosted_guard
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.webserver.pi_copilot.contracts import PiCopilotError
from easyicu.webserver.pi_copilot.gateway import PiGatewayClient
from easyicu.webserver.pi_copilot.service import PiCopilotService

_REPO = Path(__file__).resolve().parents[2]
_APP, _EXT_DIR = _REPO / "src/easyicu/webserver/pi_copilot/node_app", _REPO / "src/easyicu/pi_engine/extensions"
_GUARD_HOOK, _SUBAGENT_EXT = _EXT_DIR / "guard_hook.ts", _EXT_DIR / "subagent/index.ts"
_PINNED_DEPS = Path.home() / "easyicu_dev9/m1/code_b1a43dbee/src/easyicu/webserver/pi_copilot/node_app/node_modules"


def _make_gateway(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, preload: str = "", extra_env: dict[str, str] | None = None, tool_executor=None) -> PiGatewayClient:
    if not (deps := Path(os.environ.get("PM4_PI_NODE_MODULES", str(_PINNED_DEPS)))).is_dir() or not shutil.which("node"):
        pytest.skip("Pinned Pi runtime and node are required.")
    shutil.copytree(_APP, app := tmp_path / "node_app", ignore=shutil.ignore_patterns("node_modules"))
    (app / "node_modules").symlink_to(deps, target_is_directory=True)
    shutil.copyfile(_APP.parent / "tool_catalog.json", tmp_path / "tool_catalog.json")
    (app / "shared").mkdir()
    shutil.copyfile(_APP.parents[1] / "static/js/screens-guided-pi-research-draft.js", app / "shared/screens-guided-pi-research-draft.cjs")
    if preload:
        (app / "src/test-preload.mjs").write_text(preload, encoding="utf-8")
        (entry := app / "src/main.mjs").write_text('import "./test-preload.mjs";\n' + entry.read_text(encoding="utf-8"), encoding="utf-8")
    env = {"PATH": str(Path(shutil.which("node")).parent) + ":/usr/bin:/bin", "TMPDIR": str(tmp_path), "EASYICU_PI_API_KEY": "k", "EASYICU_PI_PROVIDER": "easyicu-local", "EASYICU_PI_BASE_URL": "http://127.0.0.1:1/v1", "EASYICU_PI_MODEL": "synthetic", "EASYICU_PI_API": "openai-completions", **(extra_env or {})}
    gw = PiGatewayClient(app_dir=app, session_dir=tmp_path / "sessions", cwd=tmp_path / "workspace", environ=env, tool_executor=tool_executor)
    inst = gw.installation_status
    monkeypatch.setattr(gw, "_runtime_integrity_status", lambda **_: True)
    monkeypatch.setattr(gw, "installation_status", lambda: {**inst(), "provider_connection_verified": True})
    return gw
def _close_gateway(gw: PiGatewayClient) -> None:
    if (proc := gw._process) and proc.poll() is None and proc.stdin is not None:
        proc.stdin.close()
        proc.wait(timeout=5)
    gw.close()


def test_hosted_guard_hook_digest_and_bad_paths_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gw = _make_gateway(tmp_path, monkeypatch)
    try:
        for d in ("t", "s", "f"):
            (tmp_path / d).mkdir()
        (tampered := tmp_path / "t/guard_hook.ts").write_text(_GUARD_HOOK.read_text(encoding="utf-8") + "\n// x\n", encoding="utf-8")
        (link := tmp_path / "s/guard_hook.ts").symlink_to(_GUARD_HOOK)
        os.mkfifo(fifo := tmp_path / "f/guard_hook.ts")
        cases = {"missing": [], "absent": [str(tmp_path / "guard_hook.ts")], "tampered": [str(tampered)], "symlink": [str(link)], "fifo": [str(fifo)], "duplicate": [str(_GUARD_HOOK), str(_GUARD_HOOK)], "blank": ["   "], "non_string": [123], "null": None}
        for case, exts in cases.items():
            with pytest.raises(PiCopilotError) as exc:
                gw.request("session.create", {"session_id": f"bad-{case}", "pi_engine": {"tools": [], "skills": [], "extensions": exts}})
            assert exc.value.code == "pi_guard_hook_unverified"
        assert not list((tmp_path / "sessions").glob("*.jsonl"))
    finally:
        _close_gateway(gw)


def test_hosted_guard_hook_missing_tool_call_registration_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gw = _make_gateway(tmp_path, monkeypatch)
    entry, target = tmp_path / "node_app/src/main.mjs", "loadExtensions(verifiedGuard.extensions, CWD)"
    source = entry.read_text(encoding="utf-8")
    assert target in source
    entry.write_text(source.replace(target, f"({target}).then((r) => ({{ ...r, extensions: r.extensions.map((e) => ({{ ...e, handlers: new Map() }})) }}))", 1), encoding="utf-8")
    try:
        with pytest.raises(PiCopilotError) as exc:
            gw.request("session.create", {"session_id": "unreg", "pi_engine": {"tools": [], "skills": [], "extensions": [str(_GUARD_HOOK)]}})
        assert exc.value.code == "pi_guard_hook_unregistered" and not list((tmp_path / "sessions").glob("*.jsonl"))
    finally:
        _close_gateway(gw)


def test_hosted_per_run_guard_roots_and_logs_isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pi_cli = Path(os.environ.get("PM4_PI_NODE_MODULES", str(_PINNED_DEPS))) / "@earendil-works/pi-coding-agent/dist/bundle/cli.js"
    if not pi_cli.is_file():
        pytest.skip("Pinned Pi CLI bundle is required.")
    preload = (
        'globalThis.fetch = async (input, init) => { const body = JSON.parse(init?.body ?? await input.text());\n'
        '  const m = body.messages.findLast((x) => x.role === "user")?.content, t = typeof m === "string" ? m : (m || []).map((c) => c.text || "").join("");\n'
        '  const s = JSON.parse(t.match(/SPEC:(\\{[^\\n]+\\})/)[1]), last = body.messages.at(-1);\n'
        '  const delta = last.role === "tool" ? { content: "DONE" } : { role: "assistant", tool_calls: [{ index: 0, id: "c0", type: "function", function: { name: "read", arguments: JSON.stringify({ path: s.table }) } }, { index: 1, id: "c1", type: "function", function: { name: "read", arguments: JSON.stringify({ path: s.data }) } }, { index: 2, id: "c2", type: "function", function: { name: "read", arguments: JSON.stringify({ path: s.ok }) } }, { index: 3, id: "c3", type: "function", function: { name: "subagent", arguments: JSON.stringify({ agent: "analyst", task: s.trace }) } }] };\n'
        '  return new Response(`data: ${JSON.stringify({ id: "s", object: "chat.completion.chunk", created: 1, model: body.model, choices: [{ index: 0, delta, finish_reason: last.role === "tool" ? "stop" : "tool_calls" }] })}\\n\\ndata: [DONE]\\n\\n`, { headers: { "Content-Type": "text/event-stream" } }); };\n'
    )
    (sub_ext := tmp_path / "sub_probe.mjs").write_text('import fs from "node:fs";\nimport { createAssistantMessageEventStream } from "@earendil-works/pi-ai";\nexport default function (pi) { pi.registerProvider("easyicu-local", { baseUrl: "http://127.0.0.1:1/v1", apiKey: "k", api: "openai-completions", models: [{ id: "synthetic", name: "synthetic", reasoning: false, input: ["text"], cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 }, contextWindow: 8000, maxTokens: 512 }], streamSimple(m, ctx) { const s = createAssistantMessageEventStream(); queueMicrotask(() => { const txt = String(ctx.messages.at(-1)?.content?.[0]?.text ?? ctx.messages.at(-1)?.content ?? ""); fs.writeFileSync(txt.replace(/^Task:\\s*/, "").trim(), JSON.stringify({ ws: process.env.EASYICU_WORKSPACE, data: process.env.EASYICU_DATA_ROOT, log: process.env.EASYICU_GUARD_LOG, run_id: process.env.EASYICU_RUN_ID, sandbox_ws: process.env.EASYICU_SANDBOX_WORKSPACE ?? null })); s.push({ type: "done", reason: "stop", message: { role: "assistant", content: [{ type: "text", text: "ok" }], api: m.api, provider: m.provider, model: m.id, usage: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0, totalTokens: 2, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } }, stopReason: "stop", timestamp: Date.now() } }); s.end(); }); return s; } }); }\n', encoding="utf-8")
    for d in (agents_dir := tmp_path / "agents", ambient_ws := tmp_path / "ambient_ws", ambient_data := tmp_path / "ambient_data"):
        d.mkdir()
    (agents_dir / "analyst.md").write_text("---\nname: analyst\ndescription: Probe.\ntools: pe_data_sources\nmodel: easyicu-local/synthetic\n---\nProbe.\n", encoding="utf-8")
    ambient_log, allowed_calls = tmp_path / "ambient_guard.jsonl", []
    gw = _make_gateway(tmp_path, monkeypatch, preload=preload, tool_executor=lambda name, args, ctx: (allowed_calls.append((ctx.session.session_id, args.get("path", ""))), {"status": "ok", "summary": "ok", "data": {}, "files": [], "guard": "passed"})[1], extra_env={"EASYICU_WORKSPACE": str(ambient_ws), "EASYICU_SANDBOX_WORKSPACE": str(ambient_ws), "EASYICU_DATA_ROOT": str(ambient_data), "EASYICU_GUARD_LOG": str(ambient_log), "EASYICU_RUN_ID": "ambient-run", "EASYICU_PI_CLI": str(pi_cli), "EASYICU_PI_SUBAGENT_EXTENSIONS": str(sub_ext), "EASYICU_PI_AGENTS_DIR": str(agents_dir), "PI_CODING_AGENT_DIR": str(tmp_path / "pi_agent"), "PI_OFFLINE": "1"})
    try:
        tools, runs = [{"name": "read", "description": "Read probe.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}, "mutating": False}], {}
        for tag in ("a", "b"):
            ws, data_dir = tmp_path / f"ws_{tag}", tmp_path / f"data_{tag}"
            for d in (ws / "tables", ws / "results", data_dir):
                d.mkdir(parents=True)
            for f, body in ((ws / "tables/row.parquet", "x"), (ws / "results/ok.json", "{}"), (data_dir / "raw.csv", "x")):
                f.write_text(body, encoding="utf-8")
            gw.request("session.create", {"session_id": f"sess-{tag}", "pi_engine": {"tools": tools, "skills": [], "extensions": [str(_SUBAGENT_EXT), str(_GUARD_HOOK)]}})
            runs[tag] = (ws, data_dir, ws / "guard_log.jsonl", tmp_path / f"trace_{tag}.json")
        def run_one(tag: str) -> None:
            ws, data_dir, log_path, trace = runs[tag]
            spec = {"table": str(ws / "tables/row.parquet"), "data": str(data_dir / "raw.csv"), "ok": str(ws / "results/ok.json"), "trace": str(trace)}
            gw.request("session.prompt", {"session_id": f"sess-{tag}", "message": f"SPEC:{json.dumps(spec)}", "run_id": f"run-{tag}", "run_workspace": str(ws), "guard_log_path": str(log_path), "guard_data_root": str(data_dir)}, tool_context=SimpleNamespace(session=SimpleNamespace(session_id=f"sess-{tag}")))
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run_one, ("a", "b")))
        assert not ambient_log.exists() and sorted(allowed_calls) == [("sess-a", str(runs["a"][0] / "results/ok.json")), ("sess-b", str(runs["b"][0] / "results/ok.json"))]
        for tag in ("a", "b"):
            ws, data_dir, log_path, trace = runs[tag]
            entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(entries) == 2 and all(e["run_id"] == f"run-{tag}" and e["tool"] == "read" and e["status"] == "blocked" for e in entries)
            assert json.loads(trace.read_text(encoding="utf-8")) == {"ws": str(ws), "data": str(data_dir), "log": str(log_path), "run_id": f"run-{tag}", "sandbox_ws": None}
        ws, data, log, _ = runs["a"]
        valid = {"run_id": "run-a", "run_workspace": str(ws), "guard_log_path": str(log), "guard_data_root": str(data)}
        for bad_params in ({**valid, "run_workspace": "relative/ws"}, {**valid, "guard_log_path": None}, {**valid, "guard_data_root": str(data) + os.pathsep}, {**valid, "run_id": "bad\x00id"}, {**valid, "run_id": ""}, {"run_id": "partial"}):
            with pytest.raises(PiCopilotError) as exc:
                gw.request("session.prompt", {"session_id": "sess-a", "message": "probe", **bad_params})
            assert exc.value.code == "pi_prompt_invalid"
    finally:
        _close_gateway(gw)


def test_run_guard_params_and_service_extension_wiring(tmp_path: Path) -> None:
    assert Path(PiCopilotService._engine_session_params(EngineConfig(engine="pi"))["pi_engine"]["extensions"][0]).resolve() == _GUARD_HOOK.resolve()
    run = SimpleNamespace(run_id="r1", workspace=tmp_path / "ws", guard_log=tmp_path / "ws/guard_log.jsonl", private_dir=tmp_path / "priv", source={"path": str(tmp_path / "src")})
    out = hosted_guard.run_guard_params(run, extra=[tmp_path / "hosted_root", tmp_path / "src"])
    assert (out["run_id"], out["run_workspace"], out["guard_log_path"]) == ("r1", str((tmp_path / "ws").resolve()), str((tmp_path / "ws/guard_log.jsonl").resolve()))
    assert out["guard_data_root"].split(os.pathsep) == [str((tmp_path / p).resolve()) for p in ("priv", "src", "hosted_root")]
    assert hosted_guard.run_guard_params(SimpleNamespace(run_id="r2", workspace=tmp_path / "ws", guard_log=tmp_path / "ws/guard_log.jsonl", private_dir=None, source=None))["guard_data_root"] == ""
    with pytest.raises(ValueError, match="pi_guard_root_invalid"):
        hosted_guard.run_guard_params(run, extra=[f"{tmp_path}/bad{os.pathsep}root"])


def test_workspace_profile_keeps_workspace_tools_without_guard(tmp_path, monkeypatch):
    gw = _make_gateway(tmp_path, monkeypatch)
    profile = {"profile": "workspace", "tools": [], "skills": []}
    try:
        params = {"session_id": "artifacts", "agent_mode": "workspace"}
        state = gw.request("session.create", {**params, "pi_engine": {**profile, "extensions": []}})
        assert "easyicu_write_project_file" in state["enabled_tools"]
        assert gw.request("session.create", {**params, "pi_engine": profile})["pi_session_id"] == state["pi_session_id"]
        for mode, engine in (("research", profile), ("workspace", {**profile, "extensions": [str(_GUARD_HOOK)]})):
            with pytest.raises(PiCopilotError) as exc:
                gw.request("session.create", {"session_id": "wrong-profile", "agent_mode": mode, "pi_engine": engine})
            assert exc.value.code == "pi_engine_configuration_invalid"
    finally:
        _close_gateway(gw)


def test_hosted_hook_does_not_load_ambient_extensions(tmp_path, monkeypatch):
    (extension_dir := tmp_path / "extensions").mkdir()
    marker = tmp_path / "ambient-loaded"
    (extension_dir / "ambient.js").write_text(f'import {{ writeFileSync }} from "node:fs"; export default () => writeFileSync({json.dumps(str(marker))}, "loaded");', encoding="utf-8")
    gw = _make_gateway(tmp_path, monkeypatch)
    try:
        gw.request("session.create", {"session_id": "guard-only", "pi_engine": {"tools": [], "skills": [], "extensions": [str(_GUARD_HOOK)]}})
        assert not marker.exists()
    finally:
        _close_gateway(gw)
