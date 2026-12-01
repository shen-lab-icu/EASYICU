"""S3054 Shard-2 carryover verification tests for pi host lifecycle & projection (rows 43, 44)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

NODE_SRC = (
    Path(__file__).resolve().parents[2]
    / "src/easyicu/webserver/pi_copilot/node_app/src"
)
LIFECYCLE_MJS = NODE_SRC / "session-lifecycle.mjs"
PROJECTION_MJS = NODE_SRC / "event-projection.mjs"
MAIN_MJS = NODE_SRC / "main.mjs"

_STUB_HOOK_JS = """\
import { registerHooks } from "node:module";
const PI_AI = `export class InMemoryCredentialStore {} export function lazyStream(){return null;} export function createAssistantMessageEventStream(){return null;}`;
const TB = `export const Type={Object:(p)=>({type:"object",properties:p}),String:()=>({type:"string"}),Optional:(x)=>x,Any:()=>({}),Array:(x)=>({type:"array",items:x}),Boolean:()=>({type:"boolean"}),Number:()=>({type:"number"}),Unsafe:(x)=>x};`;
const TBV = `export function Check(){return true;}`;
const PI_AGENT = `
export const defineTool=(s)=>s, createExtensionRuntime=()=>({}), sessionEntryToContextMessages=()=>[];
export const discoverAndLoadExtensions=async()=>({extensions:[],errors:[]});
export class SettingsManager{static inMemory(){return new SettingsManager();} setCompactionSettings(){}}
export class SessionManager{static open(){return {getEntries:()=>[],getBranch:()=>[],appendCustomEntry:()=>{},getSessionFile:()=>"",getSessionId:()=>"stub-sid"};}}
export class ModelRuntime{static async create(){return new ModelRuntime();} async setRuntimeApiKey(){} getModel(p,id){return {id:id||"stub-model",provider:p||"stub",api:"openai-responses"};}}
export async function createAgentSession(o){
  const ls=new Set(); let disp=false;
  const session={sessionId:"pi-"+Math.random().toString(36).slice(2,9),model:o.model||{id:"stub-model",provider:"stub"},thinkingLevel:o.thinkingLevel||"off",messages:[],agent:{streamFunction:()=>null},
    subscribe(fn){ls.add(fn);return ()=>ls.delete(fn);},
    async prompt(){if(globalThis.__stubToolEvent){for(const fn of ls)fn(globalThis.__stubToolEvent);} for(const fn of ls)fn({type:"agent_settled"});},
    async abort(){},dispose(){disp=true;},get isDisposed(){return disp;},
    getSessionStats(){return {tokens:{input:0,output:0,cacheRead:0,cacheWrite:0,total:0},cost:0};},
    getActiveToolNames(){return [];},setActiveToolsByName(){},setThinkingLevel(){},navigateTree(){},sendCustomMessage(){}};
  return {session};
}`;
const agent = new URL("./synthetic-agent/index.mjs", import.meta.url).href;
const loader = new URL("./synthetic-agent/core/extensions/loader.js", import.meta.url).href;
const loadExtensions = `export async function loadExtensions(paths) {
  return { extensions: paths.map(resolvedPath => ({
    resolvedPath, tools: new Map(), handlers: new Map([["tool_call", [() => undefined]]]),
  })) };
}`;
const M = new Map([["@earendil-works/pi-ai", PI_AI], ["typebox", TB], ["typebox/value", TBV]]);
registerHooks({
  resolve(s, c, n) {
    if (s === "@earendil-works/pi-coding-agent") return { url: agent, shortCircuit: true };
    if (s === loader) return { url: loader, shortCircuit: true };
    const code = M.get(s);
    return code ? { url: "data:text/javascript," + encodeURIComponent(code), shortCircuit: true } : n(s, c);
  },
  load(url, context, nextLoad) {
    if (url === agent || url === loader) {
      return { format: "module", source: url === agent ? PI_AGENT : loadExtensions, shortCircuit: true };
    }
    return nextLoad(url, context);
  },
});
"""

_SHA = "a1b2c3d4" * 8
_SAN_CASES = json.loads(
    '{"good":{"job_id":"job_alpha-01","resources":['
    f'{{"kind":"file","file":"work/table1.csv","sha256":"{_SHA.upper()}","checked_sha256":"{_SHA}"}},'
    f'{{"kind":"research_artifact","run_id":"run_a1","artifact":"plan_summary.json","sha256":"{_SHA}"}},'
    '{"kind":"native_workspace","route":"extraction","study_context_id":"ctx_a","study_revision":1,"state":"running","job_id":"job_alpha-01"},'
    '{"kind":"literature_source","url":"https://pubmed.ncbi.nlm.nih.gov/42/","title":"ICU"},'
    '{"kind":"literature_source","url":"https://doi.org/10.1000/icu.42","title":"DOI"}]},'
    '"bad":{"job_id":"../bad job","resources":['
    '{"kind":"file","file":"../secret.csv","sha256":"not-a-sha"},'
    '{"kind":"file","file":"/etc/passwd","sha256":"deadbeef"},'
    '{"kind":"research_artifact","run_id":"run_a1","artifact":"../escape.json","sha256":"1234"},'
    f'{{"kind":"research_artifact","run_id":"run_a1","artifact":"notes.txt","sha256":"{_SHA}"}},'
    '{"kind":"native_workspace","route":"extraction","study_context_id":"ctx_a","study_revision":1,"state":"running","job_id":"bad/job/id"},'
    '{"kind":"literature_source","url":"javascript:alert(1)","title":"xss"},'
    '{"kind":"literature_source","url":"https://evil.example/42/","title":"evil"}]},'
    '"live":{"job_id":"job_live-01","resources":['
    f'{{"kind":"file","file":"work/clean.csv","sha256":"{_SHA}"}},'
    '{"kind":"file","file":"../traversal.csv","sha256":"bad"},'
    '{"kind":"literature_source","url":"javascript:alert(1)","title":"xss"}]}}'
)


def _node() -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("node binary unavailable")
    return node


def _req(rid: str, method: str, params: dict) -> dict:
    return {
        "protocol_version": "easyicu.pi-copilot/1",
        "kind": "request",
        "request_id": rid,
        "method": method,
        "params": params,
    }


def _env(tmp_path: Path, name: str, **extra: str) -> dict[str, str]:
    keys = (
        ("PATH", os.environ.get("PATH", "")),
        ("HOME", str(tmp_path)),
        ("TMPDIR", str(tmp_path)),
        ("EASYICU_PI_SESSION_DIR", str(tmp_path / name)),
        ("EASYICU_PI_API_KEY", "stub-key"),
        ("EASYICU_PI_PROVIDER", "stub"),
        ("EASYICU_PI_MODEL", "stub-model"),
    )
    return {**dict(keys), **extra}


def _rpc(
    node: str, preload: Path, env: dict[str, str], reqs: list[dict], out_file: Path
) -> tuple[dict, list]:
    driver = f"""\
import {{ spawn }} from "node:child_process";
import {{ writeFileSync }} from "node:fs";
import {{ createInterface }} from "node:readline";
const reqs = {json.dumps(reqs)};
const child = spawn({json.dumps(node)}, ["--import", {json.dumps(preload.as_uri())}, {json.dumps(str(MAIN_MJS))}], {{ env: {json.dumps(env)}, stdio: ["pipe", "pipe", "pipe"] }});
const responses = {{}}, events = []; let idx = 0;
const rl = createInterface({{ input: child.stdout }});
const send = () => idx < reqs.length ? child.stdin.write(JSON.stringify(reqs[idx]) + "\\n") : child.stdin.end();
rl.on("line", (l) => {{ if (!l.trim()) return; const m = JSON.parse(l); if (m.kind === "event") events.push(m.event); else if (m.kind === "response") {{ responses[m.request_id] = m; if (m.request_id === reqs[idx]?.request_id) {{ idx += 1; send(); }} }} }});
send(); child.on("close", (code) => {{ writeFileSync({json.dumps(str(out_file))}, JSON.stringify({{ code: code ?? 0, responses, events }})); }});
"""
    cmd = [node, "--input-type=module", "-e", driver]
    subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=15)
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["code"] == 0
    return data["responses"], data["events"]


def _ev(cid: str, details: dict) -> dict:
    res = {"content": [{"type": "text", "text": "ok"}], "details": details}
    return {
        "type": "tool_execution_end",
        "toolCallId": cid,
        "toolName": "pe_results_record",
        "isError": False,
        "result": res,
    }


def test_row43_pi_host_session_lifecycle_idle_capacity_and_memory(
    tmp_path: Path,
) -> None:
    """Row 43: idle suspension, concurrency capacity limits, and memory-pressure eviction."""
    node = _node()
    script = f"""\
import {{ HotSessionLifecycle, sessionLifecycleConfig }} from {json.dumps(LIFECYCLE_MJS.as_uri())};
let now = 1_000_000, rss = 100 * 1024 * 1024; const sessions = new Map(), activeRequests = new Map(), disposed = [];
const mk = (id) => sessions.set(id, {{ externalId: id, lastAccessedAt: now, unsubscribe: () => {{}}, session: {{ dispose: () => disposed.push(id) }} }});
const cfg = sessionLifecycleConfig({{ EASYICU_PI_MAX_OPEN_SESSIONS: "2", EASYICU_PI_SESSION_IDLE_SECONDS: "60", EASYICU_PI_SOFT_RSS_MB: "256", EASYICU_PI_EMERGENCY_RSS_MB: "320" }}, {{ totalMemoryBytes: 8 * 1024 ** 3 }});
const lc = new HotSessionLifecycle({{ sessions, activeRequests, config: cfg, now: () => now, rssBytes: () => rss }});
mk("s_old"); now += 70_000; mk("s_fresh"); const idleEvicted = lc.suspendIdle();
now += 1_000; mk("s_lru"); lc.admit({{ incoming: 1 }}); const afterLru = [...sessions.keys()];
mk("s_busy1"); activeRequests.set("s_lru", "q1"); activeRequests.set("s_busy1", "q2");
let capacityCode = null; try {{ lc.admit({{ incoming: 1 }}); }} catch (e) {{ capacityCode = e.code; }}
activeRequests.delete("s_lru"); rss = 270 * 1024 * 1024; const softEvicted = lc.relieveMemoryPressure();
rss = 350 * 1024 * 1024; let memCode = null; try {{ lc.admit({{ incoming: 0 }}); }} catch (e) {{ memCode = e.code; }}
console.log(JSON.stringify({{ idleEvicted, afterLru, capacityCode, softEvicted, memCode, disposed }}));
"""
    cmd = [node, "--input-type=module", "-e", script]
    out = json.loads(
        subprocess.run(
            cmd, capture_output=True, text=True, check=True, timeout=15
        ).stdout
    )
    assert (out["idleEvicted"], out["afterLru"], out["softEvicted"]) == (
        1,
        ["s_lru"],
        1,
    )
    assert out["capacityCode"] == "pi_shell_session_capacity"
    assert out["memCode"] == "pi_shell_memory_pressure"
    assert set(out["disposed"]) == {"s_old", "s_fresh", "s_lru"}

    # Live main.mjs pi host process enforces max_open_sessions=1 across pi_engine sessions
    hook = tmp_path / "stub_pi.mjs"
    hook.write_text(_STUB_HOOK_JS, encoding="utf-8")
    run_dir = tmp_path / "pi_run"
    run_dir.mkdir()
    guard = NODE_SRC.parents[3] / "pi_engine/extensions/guard_hook.ts"
    pi = {"run_dir": str(run_dir), "tools": [], "skills": [], "extensions": [str(guard)]}
    reqs = [
        _req(
            "r1",
            "session.create",
            {"session_id": "pi_s1", "agent_mode": "research", "pi_engine": pi},
        ),
        _req(
            "r2",
            "session.create",
            {"session_id": "pi_s2", "agent_mode": "research", "pi_engine": pi},
        ),
        _req("r3", "runtime.status", {}),
        _req("r4", "runtime.maintain", {}),
    ]
    env = _env(
        tmp_path,
        "sessions",
        EASYICU_PI_MAX_OPEN_SESSIONS="1",
        EASYICU_PI_SESSION_IDLE_SECONDS="60",
    )
    resps, _ = _rpc(node, hook, env, reqs, tmp_path / "rpc_r43.json")
    assert all(resps[k]["ok"] is True for k in ("r1", "r2", "r3", "r4"))
    m = resps["r4"]["result"]
    assert (m["hot_sessions"], m["suspended_sessions"], m["max_open_sessions"]) == (
        1,
        1,
        1,
    )


def test_row44_pi_host_event_projection_sanitizers(tmp_path: Path) -> None:
    """Row 44: sanitize file paths, job IDs, artifact names, SHA-256 digests, literature URLs."""
    node = _node()
    payload = {k: _ev(f"tc-{k}", _SAN_CASES[k]) for k in ("good", "bad")}
    script = (
        f"import {{ normalizePiEvent }} from {json.dumps(PROJECTION_MJS.as_uri())};"
        f"const p={json.dumps(payload)};"
        "console.log(JSON.stringify({good:normalizePiEvent(p.good),bad:normalizePiEvent(p.bad)}));"
    )
    cmd = [node, "--input-type=module", "-e", script]
    data = json.loads(
        subprocess.run(
            cmd, capture_output=True, text=True, check=True, timeout=15
        ).stdout
    )
    good, bad = data["good"], data["bad"]
    assert (good["type"], good["job_id"], len(good["resources"])) == (
        "tool_end",
        "job_alpha-01",
        5,
    )
    gr = good["resources"]
    assert (gr[0]["file"], gr[0]["sha256"], gr[0]["checked_sha256"]) == (
        "work/table1.csv",
        _SHA,
        _SHA,
    )
    assert (gr[1]["artifact"], gr[1]["sha256"], gr[2]["job_id"]) == (
        "plan_summary.json",
        _SHA,
        "job_alpha-01",
    )
    assert gr[3]["url"] == "https://pubmed.ncbi.nlm.nih.gov/42/"
    assert gr[4]["url"] == "https://doi.org/10.1000/icu.42"
    assert bad.get("job_id", "") == ""
    bad_kinds = {"file", "research_artifact", "literature_source"}
    assert all(r.get("kind") not in bad_kinds for r in bad.get("resources", []))
    assert all(r.get("job_id", "") == "" for r in bad.get("resources", []))

    # Live main.mjs:1518 pi-session event projection strips adversarial fields
    hook = tmp_path / "stub_pi.mjs"
    hook.write_text(_STUB_HOOK_JS, encoding="utf-8")
    trig = tmp_path / "emit_hook.mjs"
    ev_json = json.dumps(_ev("tc-live", _SAN_CASES["live"]))
    trig.write_text(
        f"import {json.dumps(hook.as_uri())};\nglobalThis.__stubToolEvent = {ev_json};\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "pi_run_ev"
    run_dir.mkdir()
    guard = NODE_SRC.parents[3] / "pi_engine/extensions/guard_hook.ts"
    pi = {"run_dir": str(run_dir), "tools": [], "skills": [], "extensions": [str(guard)]}
    reqs = [
        _req(
            "e1",
            "session.create",
            {"session_id": "pi_ev1", "agent_mode": "research", "pi_engine": pi},
        ),
        _req(
            "e2",
            "session.prompt",
            {
                "session_id": "pi_ev1", "message": "Record results.",
                "run_id": "synthetic-event", "run_workspace": str(run_dir),
                "guard_log_path": str(run_dir / "guard.jsonl"), "guard_data_root": "",
            },
        ),
    ]
    resps, events = _rpc(
        node, trig, _env(tmp_path, "sessions_ev"), reqs, tmp_path / "rpc_r44.json"
    )
    assert resps["e1"]["ok"] is True and resps["e2"]["ok"] is True
    ends = [e for e in events if e.get("type") == "tool_end"]
    assert (
        len(ends) == 1
        and ends[0]["job_id"] == "job_live-01"
        and len(ends[0]["resources"]) == 1
    )
    assert (ends[0]["resources"][0]["file"], ends[0]["resources"][0]["sha256"]) == (
        "work/clean.csv",
        _SHA,
    )
