"""Pi-host session lifecycle & single UI event-projection sanitiser contracts (X167)."""

from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from easyicu.webserver import jobs as web_jobs
from easyicu.webserver import settings, study_contexts
from easyicu.webserver.pi_copilot.contracts import PiCopilotError, PiSessionRecord
from easyicu.webserver.pi_copilot.gateway import PiGatewayClient, _PendingRequest
from easyicu.webserver.pi_copilot.project_authority import ProjectAuthorityStore
from easyicu.webserver.pi_copilot.projections import project_browser_pi_event
from easyicu.webserver.pi_copilot.resource_lifecycle import WebMemoryAdmission, WebMemoryPolicy
from easyicu.webserver.pi_copilot.service import PiCopilotService
from tests.support.node import run_node
from tests.webserver.copilot.pi_copilot_contract_fixtures import seal_synthetic_session

REPO_ROOT = Path(__file__).resolve().parents[3]
NODE_SRC = REPO_ROOT / "src/easyicu/webserver/pi_copilot/node_app/src"
JS_SRC = REPO_ROOT / "src/easyicu/webserver/static/js"
_SHA = "a1b2c3d4" * 8


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    return node


def test_idle_sweep_suspends_hot_session_and_next_message_resumes_persisted_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Idle sweep disposes idle hot sessions; next message transparently reopens session_file."""
    node = _node()
    script = f"""
      import {{ HotSessionLifecycle }} from {json.dumps((NODE_SRC / "session-lifecycle.mjs").as_uri())};
      const disposed = [];
      const sessions = new Map([
        ["idle_1", {{ externalId: "idle_1", lastAccessedAt: 1_000, unsubscribe: () => {{}}, session: {{ isStreaming: false, dispose: () => disposed.push("idle_1") }} }}],
        ["busy_1", {{ externalId: "busy_1", lastAccessedAt: 1_000, unsubscribe: () => {{}}, session: {{ isStreaming: true, dispose: () => disposed.push("busy_1") }} }}],
      ]);
      const lc = new HotSessionLifecycle({{
        sessions, activeRequests: new Map(),
        config: {{ maxOpenSessions: 4, idleMs: 5_000, softRssBytes: 1e9, emergencyRssBytes: 2e9 }},
        now: () => 10_000, rssBytes: () => 100,
      }});
      lc.startIdleSweep({{ intervalMs: 15 }});
      await new Promise((r) => setTimeout(r, 60));
      const snap = {{ disposed: [...disposed], remaining: [...sessions.keys()], suspended: lc.suspendedSessions }};
      lc.shutdown();
      console.log(JSON.stringify(snap));
    """
    assert json.loads(run_node(node, script, module=True, check=True).stdout) == {
        "disposed": ["idle_1"], "remaining": ["busy_1"], "suspended": 1,
    }

    calls: list[tuple[str, dict[str, Any]]] = []
    hot: set[str] = set()
    persisted_file = str(tmp_path / "sessions" / "s_idle.jsonl")

    class _FakeGateway:
        environ = {"EASYICU_PI_PROVIDER": "easyicu-local", "EASYICU_PI_API_KEY": "k"}
        declared_cwd = tmp_path / "ws"
        session_dir = tmp_path / "sessions"

        def request(self, method: str, params: dict[str, Any], **_kw: Any) -> dict[str, Any]:
            calls.append((method, dict(params)))
            sid = str(params.get("session_id") or "")
            if method == "session.state" and sid not in hot:
                raise PiCopilotError("pi_session_not_open", "Session suspended", status_code=502)
            if method == "session.create":
                hot.add(sid)
            return {"session_id": sid, "session_file": params.get("session_file", persisted_file), "message_count": 2}

        def close(self) -> None:
            return None

    (tmp_path / "ws").mkdir()
    monkeypatch.setattr(settings, "load_settings", lambda: {"ai_enabled": True})
    svc = PiCopilotService(store_path=tmp_path / "store.json", gateway=_FakeGateway())
    rec = PiSessionRecord(session_id="pi_resume_1", project_id="proj_1", pi_session_id="synthetic-journal")
    rec = seal_synthetic_session(monkeypatch, rec, Path(persisted_file))
    state = svc._ensure_open(rec)
    assert [m for m, _ in calls] == ["session.state", "session.state", "session.create"]
    assert calls[2][1]["session_file"] == persisted_file and state["message_count"] == 2 and "pi_resume_1" in hot


def test_idle_window_starts_when_long_host_turn_finishes() -> None:
    script = f"""
      import assert from "node:assert/strict";
      import {{ HotSessionLifecycle }} from {json.dumps((NODE_SRC / "session-lifecycle.mjs").as_uri())};
      let now = 1_000;
      const record = {{ externalId: "demo", lastAccessedAt: now }};
      const sessions = new Map([[record.externalId, record]]);
      const activeRequests = new Map();
      const lc = new HotSessionLifecycle({{
        sessions, activeRequests, config: {{ idleMs: 5_000 }}, now: () => now,
      }});
      lc.touch(record.externalId);
      activeRequests.set(record.externalId, "turn");
      now = 10_000;
      assert.equal(lc.suspendIdle(), 0);
      assert.equal(activeRequests.delete(record.externalId), true);
      assert.equal(lc.suspendIdle(), 0);
      now = 14_999;
      assert.equal(activeRequests.delete(record.externalId), false);
      assert.equal(lc.suspendIdle(), 0);
      now = 15_000;
      assert.equal(lc.suspendIdle(), 1);
    """
    run_node(_node(), script, module=True, check=True)


def test_concurrency_cap_and_memory_pressure_refuse_with_429_and_bilingual_copy() -> None:
    """Capacity/pressure refusals map to HTTP 429 + EN/ZH copy in Python and browser JS."""
    gw = PiGatewayClient(environ={"EASYICU_PI_API_KEY": "k"})
    for code in ("pi_shell_session_capacity", "pi_shell_memory_pressure"):
        pending = _PendingRequest()
        gw._pending["req-1"] = pending
        gw._handle_payload({
            "protocol_version": "easyicu.pi-copilot/1", "kind": "response", "request_id": "req-1",
            "ok": False, "error": {"code": code, "message": "raw", "details": {"hot_sessions": 2}},
        })
        err = pending.error
        assert isinstance(err, PiCopilotError) and err.code == code and err.status_code == 429
        msgs = err.details["messages"]
        assert msgs["en"] and any("\u4e00" <= c <= "\u9fff" for c in msgs["zh"])

    admission = WebMemoryAdmission(WebMemoryPolicy(soft_rss_mb=512, emergency_rss_mb=640))
    with pytest.raises(PiCopilotError) as exc:
        admission.require_capacity(rss_mb=700)
    assert exc.value.status_code == 429 and exc.value.details["messages"]["en"] and exc.value.details["messages"]["zh"]

    node = _node()
    js_script = f"""
      const fs = require("node:fs"), vm = require("node:vm"), path = require("node:path");
      const dir = {json.dumps(str(JS_SRC))};
      function render(lang, code) {{
        const ctx = vm.createContext({{ window: {{ EU_HTML: {{ esc: String }} }} }});
        for (const f of ["screens-guided-pi-modules.js", "screens-guided-pi-error-text.js"])
          vm.runInContext(fs.readFileSync(path.join(dir, f), "utf8"), ctx);
        const o = ctx.window.EasyICU.guidedPi.require("errorText").create({{
          tr: (en, zh) => lang === "zh" ? zh : en, staticPreview: () => false,
        }});
        return [o.errorText({{ code, status: 429 }}), o.jobErrorText(code)];
      }}
      console.log(JSON.stringify({{
        cap_en: render("en", "pi_shell_session_capacity"), cap_zh: render("zh", "pi_shell_session_capacity"),
        mem_en: render("en", "pi_shell_memory_pressure"), mem_zh: render("zh", "pi_shell_memory_pressure"),
      }}));
    """
    rendered = json.loads(run_node(node, js_script, module=False, check=True).stdout)
    for key in ("cap_en", "mem_en"):
        assert all("pi_shell_" not in t and "HTTP" not in t and len(t) > 15 for t in rendered[key])
    for key in ("cap_zh", "mem_zh"):
        assert all("pi_shell_" not in t and any("\u4e00" <= c <= "\u9fff" for c in t) for t in rendered[key])


def test_host_memory_pressure_evicts_lru_idle_session_never_mid_turn(tmp_path: Path) -> None:
    """Host soft/emergency pressure evicts LRU idle first and never touches mid-turn sessions."""
    node = _node()
    script = f"""
      import {{ HotSessionLifecycle }} from {json.dumps((NODE_SRC / "session-lifecycle.mjs").as_uri())};
      const disposed = [];
      const mk = (id, t, streaming = false) => ({{
        externalId: id, lastAccessedAt: t, unsubscribe: () => {{}},
        session: {{ isStreaming: streaming, dispose: () => disposed.push(id) }},
      }});
      const sessions = new Map([
        ["s_active_oldest", mk("s_active_oldest", 100)], ["s_stream_old", mk("s_stream_old", 150, true)],
        ["s_idle_lru", mk("s_idle_lru", 200)], ["s_idle_newer", mk("s_idle_newer", 300)],
      ]);
      const lc = new HotSessionLifecycle({{
        sessions, activeRequests: new Map([["s_active_oldest", "req-1"]]),
        config: {{ maxOpenSessions: 8, idleMs: 60_000, softRssBytes: 512e6, emergencyRssBytes: 768e6 }},
        now: () => 1_000, rssBytes: () => 50e6,
      }});
      const softN = lc.relieveMemoryPressure({{ pressure: "soft" }});
      const afterSoft = [...sessions.keys()];
      const emergN = lc.relieveMemoryPressure({{ pressure: "emergency" }});
      console.log(JSON.stringify({{ softN, afterSoft, emergN, afterEmerg: [...sessions.keys()], disposed }}));
    """
    out = json.loads(run_node(node, script, module=True, check=True).stdout)
    assert out["softN"] == 1 and out["afterSoft"] == ["s_active_oldest", "s_stream_old", "s_idle_newer"]
    assert out["emergN"] == 1 and out["afterEmerg"] == ["s_active_oldest", "s_stream_old"]
    assert out["disposed"] == ["s_idle_lru", "s_idle_newer"]

    maintained: list[tuple[str, str]] = []

    class _GW:
        declared_cwd = tmp_path

        def maintain_sessions(self, *, exclude_session_id: str = "", memory_pressure: str = "") -> dict[str, Any]:
            maintained.append((exclude_session_id, memory_pressure))
            return {"maintained": True}

    class _SoftMem(WebMemoryAdmission):
        def status(self, *, rss_mb: float | None = None) -> dict[str, object]:
            return super().status(rss_mb=600)

        def require_capacity(self, *, rss_mb: float | None = None) -> dict[str, object]:
            return self.status(rss_mb=600)

    svc = PiCopilotService(
        store_path=tmp_path / "s.json", gateway=_GW(),
        memory_admission=_SoftMem(WebMemoryPolicy(soft_rss_mb=512, emergency_rss_mb=768)),
    )
    svc._admit_new_work(exclude_session_id="s_keep")
    assert maintained == [("s_keep", "soft")]


def test_browser_event_sanitiser_strips_all_five_leak_kinds_and_wires_live_emit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single browser event sanitiser blocks paths, bad job IDs, bad artifacts, bad SHA-256, bad URLs."""
    for bad in (None, "raw", {"type": "thinking_delta", "delta": "x"}, {"type": "model_changed"}, {"type": "debug_dump"}):
        assert project_browser_pi_event(bad) is None
    assert project_browser_pi_event({"type": "run_start", "at": "t", "job_id": "job_1", "host_path": "/etc/passwd"}) == {
        "type": "run_start", "at": "",
    }
    unsafe_owner = project_browser_pi_event({"type": "tool_end", "at": "t", "tool_call_id": "c", "tool_name": "x", "status": "ok", "code": "ok", "owner": "/Users/a/b"})
    assert unsafe_owner["tool_call_id"].startswith("call-")
    assert unsafe_owner == {"type": "tool_end", "at": "", "tool_call_id": unsafe_owner["tool_call_id"],
                            "tool_name": "tool", "status": "ok", "code": "ok"}

    tool_ev = project_browser_pi_event({
        "type": "tool_end", "at": "2026-11-30T00:00:00Z", "tool_call_id": "tc-1",
        "tool_name": "pe_results_record", "status": "ok", "code": "ok",
        "job_id": "../bad job", "host_path": "/Users/alice/secret.csv",
        "required_action": "run", "grantable_by_turn": True,
        "resources": [
            {"kind": "file", "file": "/etc/passwd", "sha256": _SHA},
            {"kind": "file", "file": r"C:\Users\alice\raw.csv", "sha256": _SHA},
            {"kind": "file", "file": "../escape.csv", "sha256": _SHA},
            {"kind": "file", "file": "work/table1.csv", "sha256": "not-a-sha"},
            {"kind": "research_artifact", "run_id": "run_1", "artifact": "notes.txt", "sha256": _SHA},
            {"kind": "research_artifact", "run_id": "run_1", "artifact": "..json", "sha256": _SHA},
            {"kind": "research_artifact", "run_id": "run_1", "artifact": "agent_plan.json", "sha256": _SHA.upper()},
            {"kind": "research_document", "run_id": "run_1", "artifact": "secret.pdf", "sha256": _SHA},
            {"kind": "literature_source", "url": "https://evil.example/42/", "title": "bad"},
            {"kind": "literature_source", "url": "https://doi.org/10.1000/../../x", "title": "trav"},
            {"kind": "literature_source", "url": "https://pubmed.ncbi.nlm.nih.gov/42/", "title": "ok"},
        ],
        "idea_mining": {
            "run_id": "idea_1", "selected_idea_id": "cand_1",
            "idea": {
                "idea_title": "Safe title",
                "design_support": {
                    "card_id": "c1", "file_sha256": "bad-sha",
                    "citations": [
                        {"citation_id": "k1", "title": "Good", "url": "https://doi.org/10.1000/icu.42"},
                        {"citation_id": "k2", "title": "Bad", "url": "javascript:alert(1)"},
                    ],
                },
            },
        },
    })
    assert tool_ev is not None and "job_id" not in tool_ev and "host_path" not in tool_ev
    assert tool_ev["required_action"] == "run" and tool_ev["grantable_by_turn"] is True
    assert len(tool_ev["resources"]) == 2
    assert tool_ev["resources"][0]["artifact"] == "agent_plan.json" and tool_ev["resources"][0]["sha256"] == _SHA
    assert tool_ev["resources"][1]["url"] == "https://pubmed.ncbi.nlm.nih.gov/42/"
    ds = tool_ev["idea_mining"]["idea"]["design_support"]
    assert "file_sha256" not in ds and ds["citations"][0]["url"] == "https://doi.org/10.1000/icu.42" and "url" not in ds["citations"][1]

    delta_ev = project_browser_pi_event(
        {"type": "text_complete", "at": "t", "delta": f"Checked /Users/alice/raw.csv ../secret.csv job_9b80fa4c {_SHA} lactate cohort.", "extra_path": "/private/leak"}
    )
    assert delta_ev is not None and "extra_path" not in delta_ev and "lactate cohort." in delta_ev["delta"]
    assert all(tok not in delta_ev["delta"] for tok in ("/Users/", "../secret", "job_9b80fa4c", _SHA))

    node = _node()
    mjs = f"""
      import {{ normalizePiEvent }} from {json.dumps((NODE_SRC / "event-projection.mjs").as_uri())};
      const receipt = normalizePiEvent({{
        type: "tool_execution_end", toolCallId: "t1", toolName: "pe_results_record", isError: false,
        result: {{ details: {{ job_id: "job..bad", resources: [
          {{ kind: "file", file: "C:\\\\Users\\\\alice\\\\raw.csv", sha256: {_SHA!r} }},
          {{ kind: "research_artifact", run_id: "run_1", artifact: "..json", sha256: {_SHA!r} }},
          {{ kind: "literature_source", url: "https://doi.org/10.1000/../../x", title: "bad" }},
        ] }} }}
      }});
      const update = (event) => normalizePiEvent({{ type: "message_update", assistantMessageEvent: event }});
      const pathParts = ["/fixture/pri", "vate.csv"];
      const digestParts = [{_SHA[:32]!r}, {_SHA[32:]!r}];
      const fragments = [...pathParts, ...digestParts].map(delta => update({{type: "text_delta", delta}}));
      const complete = normalizePiEvent({{type: "message_end", message: {{role: "assistant", content: [
        {{type: "text", text: "Lactate " + pathParts.join("") + " " + digestParts.join("")}},
      ]}}}});
      const start = normalizePiEvent({{type: "tool_execution_start", toolName: "easyicu_read_project_file",
        toolCallId: "call-fixture", args: {{file: "fixture/private.csv"}}}});
      console.log(JSON.stringify({{receipt, fragments, complete, start}}));
    """
    node_ev = json.loads(run_node(node, mjs, module=True, check=True).stdout)
    assert "job_id" not in node_ev["receipt"] and not node_ev["receipt"].get("resources")
    assert node_ev["fragments"] == [None] * 4 and "resource" not in node_ev["start"]
    completed = project_browser_pi_event(node_ev["complete"])
    assert [block.strip() for block in completed["text_blocks"]] == ["Lactate"]

    emitted: list[dict[str, Any]] = []
    orig_emit = web_jobs.Job.emit
    monkeypatch.setattr(web_jobs.Job, "emit", lambda self, ev: (emitted.append(ev), orig_emit(self, ev))[1])
    monkeypatch.setattr(settings, "load_settings", lambda: {"ai_enabled": True})
    monkeypatch.setattr(study_contexts, "get_context", lambda cid: {"id": cid, "revision": 0})
    tracked = []
    monkeypatch.setattr(PiCopilotService, "_watch_child_job_for_replay",
                        lambda self, **coordinates: tracked.append(coordinates["job_id"]))

    class _EmitGW:
        environ = {"EASYICU_PI_PROVIDER": "easyicu-local", "EASYICU_PI_API_KEY": "k"}
        declared_cwd = tmp_path / "w"

        def request(self, method: str, params: dict[str, Any], **kw: Any) -> dict[str, Any]:
            if method == "session.prompt" and kw.get("event_sink"):
                kw["event_sink"]({"type": "tool_end", "at": "t", "tool_call_id": "c1", "tool_name": "x", "status": "ok", "code": "ok", "host_path": "/Users/a/b", "job_id": "../bad"})
                kw["event_sink"]({"type": "text_complete", "at": "t", "delta": f"Read /Users/a/b {_SHA} ok."})
                kw["event_sink"]({
                    "type": "tool_end", "tool_name": "easyicu_request_replan",
                    "status": "ok", "is_error": False, "code": "easyicu_full_run_submitted",
                    "job_id": "child-synthetic",
                    "receipt": {"study_family": "descriptive_epidemiology",
                                "question_evidence": ["/fixture/private.csv"]},
                })
            return {"session_id": params.get("session_id"), "transcript": [{"role": "assistant", "stop_reason": "stop", "content": [{"type": "text", "text": "ok"}]}], "message_count": 1}

        def close(self) -> None:
            return None

    (tmp_path / "w").mkdir()
    proj_store = ProjectAuthorityStore(tmp_path / "proj.json")
    proj_store.bind("proj_emit", "ctx_emit")
    svc = PiCopilotService(store_path=tmp_path / "st.json", gateway=_EmitGW(), project_store=proj_store)
    svc._save_record(PiSessionRecord(
        session_id="pi_emit_1", project_id="proj_emit", agent_mode="workspace",
        external_llm_opt_in=True, binding=svc._binding_for_context({"id": "ctx_emit", "revision": 0}),
    ))
    res = svc.send_message("pi_emit_1", project_id="proj_emit", message="Summarize lactate", message_origin="typed")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and web_jobs.MANAGER.get(res["job_id"]).status == "running":
        threading.Event().wait(0.02)
    pi_events = [row["event"] for row in emitted if row.get("type") == "pi_event"]
    assert len(pi_events) == 3
    assert tracked == ["child-synthetic"]
    assert pi_events[2]["receipt"]["question_evidence"] == []
    assert "host_path" not in pi_events[0] and "job_id" not in pi_events[0]
    assert "/Users/" not in pi_events[1]["delta"] and _SHA not in pi_events[1]["delta"]
