"""Exercise the host attachment owners and the Pi sidecar's RPC handlers."""

import json
import shutil
import time
from pathlib import Path

import pytest

from easyicu.webserver import jobs
from easyicu.webserver.mention_objects import file_id
from easyicu.webserver.pi_copilot.contracts import PiCopilotError
from tests.support.node import run_node
from tests.support.skill_attachments import _session, registry as registry, service as service
from tests.webserver.copilot.pi_copilot_contract_fixtures import study_state as study_state

PROJECT = "synthetic-project"
MESSAGE = "Explain the synthetic setup."
NODE_SRC = Path("src/easyicu/webserver/pi_copilot/node_app/src").resolve()


@pytest.fixture
def host(service, registry, monkeypatch):
    monkeypatch.delenv("EASYICU_ENGINE", raising=False)
    return service, registry


def install(registry, name="synthetic-helper", prose="Use concise, multi-word labels."):
    skill = registry.install_skill(
        f"---\nname: {name}\ndescription: Synthetic helper\n---\n{prose}"
    )
    return {"source": "user", "id": name, "digest": skill["digest"]}


def send(service, sid, method="session.prompt", **kwargs):
    result = service.send_message(sid, project_id=PROJECT, message=MESSAGE, **kwargs)
    deadline = time.monotonic() + 8
    job = jobs.MANAGER.get(result["job_id"])
    while job.status == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert job.status == "done", job.error
    return [params for name, params, _ in service.gateway.calls if name == method][-1]


def sidecar(params, previous=None, *, malformed=False):
    if (node := shutil.which("node")) is None:
        pytest.skip("Node.js is unavailable")
    source = (NODE_SRC / "main.mjs").read_text()
    prompt = source.split("function modelPrompt(", 1)[1].split("function userPromptStudySnapshot", 1)[0]
    handlers = source.split("async function promptSession(", 1)[1].split("async function retryWorkspaceSession(", 1)[0]
    script = f"""
      import {{ createHash }} from "node:crypto";
      import {{ attachedSkillContext, mentionedObjectContext, piTurnContext, ATTACHED_SKILL_MARKER }}
        from {json.dumps((NODE_SRC / "attached-skills.mjs").as_uri())};
      const HOST_LANGUAGE_MARKER = "\\n\\n[EASYICU_INTERNAL_RESPONSE_LANGUAGE_V1]\\n";
      const HOST_STUDY_EXTRACTION_INTENT = "extract", HOST_EXPOSURE_REPLAN_INTENT = "replan";
      const PLAN_LIFECYCLE_WORKFLOW_CODES = new Set(), MAX_TEXT_CHARS = 12000;
      const boundedText = (value, size) => String(value ?? "").slice(0, size);
      const assertExactKeys = (value, keys) => {{
        if (Object.keys(value).some(key => !keys.has(key))) throw Error("Unexpected parameter");
      }};
      const noop = () => {{}}, sessionState = () => ({{}}), userPromptStudySnapshot = noop;
      const sessionLifecycle = {{ admit: noop, touch: noop }};
      const params = {json.dumps(params)}, previous = {json.dumps(previous)};
      let outgoing;
      const record = {{
        piEngine: true, language: "en",
        budgetGuard: {{ beginMessage: noop, endMessage: noop }},
        researchContext: {{ beginTurn: noop, endTurn: noop }},
        sessionManager: {{ appendCustomEntry: noop, getBranch: () => [
          {{ id: "user", type: "message", message: {{ role: "user", content: previous ?? outgoing }} }}
        ] }},
        session: {{ prompt: text => {{ outgoing = text; }}, getActiveToolNames: () => [],
          setActiveToolsByName: noop, navigateTree: () => ({{ cancelled: false }}) }}
      }};
      const sessions = new Map([[params.session_id, record]]), activeRequestBySession = new Map();
      function modelPrompt({prompt}
      async function promptSession({handlers}
      try {{
        await (previous ? regenerateSession : promptSession)("request", params);
        const target = regenerateTarget(record, "user");
        console.log(JSON.stringify({{ outgoing, plain: modelPrompt(params.message, "en"),
          inspection: {{ message: target.message, turn_index: target.turnIndex,
            pi_turn_context_sha256: target.piTurnContextSha256 }} }}));
      }} catch (err) {{
        if (!{str(malformed).lower()}) throw err;
        console.log(JSON.stringify({{ error: err.code, sent: outgoing !== undefined }}));
      }}
    """
    return json.loads(run_node(node, script, module=True, check=True).stdout)


def test_frozen_prompt_and_regeneration(host, monkeypatch):
    service, registry = host
    skill = install(registry)
    sid = _session(service)["session_id"]
    install(registry, prose="A newer copy must stay out of the turn.")
    artifact = "synthetic/private-result.md"
    secret_row = "patient_id: synthetic-subject\nmeasurement: 191.25\nn=3"
    written = service.workspace.write_file(PROJECT, artifact, secret_row)
    refs = [
        service.resolve_mention(sid, project_id=PROJECT, kind=kind, id=key)["reference"]
        for kind, key in [("concept", "lact"), ("file", file_id(PROJECT, artifact))]
    ]
    original = sidecar(send(service, sid, attached_skills=[skill], mentions=refs))
    outgoing = original["outgoing"]
    assert all(ref["digest"] in outgoing for ref in [skill, *refs])
    assert "Use concise, multi-word labels." in outgoing and "user advisory only" in outgoing
    assert '"definitions":' in outgoing and "unvalidated_artifact" in outgoing
    canaries = [artifact, "synthetic-subject", "191.25", "n=3", "newer copy"]
    assert all(part not in outgoing for part in canaries)
    gateway_request = service.gateway.request

    def inspect(method, params, **kwargs):
        if method == "session.regenerate.inspect":
            return original["inspection"]
        return gateway_request(method, params, **kwargs)

    monkeypatch.setattr(service.gateway, "request", inspect)
    regen = send(service, sid, "session.regenerate", regenerate_user_entry_id="user")
    assert sidecar(regen, outgoing)["outgoing"] == outgoing
    plain = sidecar(send(service, sid))
    assert plain["outgoing"].encode() == plain["plain"].encode()
    target = {"project_id": PROJECT, "message": MESSAGE, "regenerate_user_entry_id": "user"}
    expected = original["inspection"]["pi_turn_context_sha256"]
    original["inspection"]["pi_turn_context_sha256"] = "f" * 64
    with pytest.raises(PiCopilotError) as stale:
        service.send_message(sid, **target)
    assert stale.value.code == "pi_turn_context_stale"
    original["inspection"]["pi_turn_context_sha256"] = expected
    service.workspace.edit_file(PROJECT, artifact, old_text="measurement",
                                new_text="changed", expected_sha256=written["sha256"])
    with pytest.raises(PiCopilotError, match="mention_stale"):
        service.send_message(sid, **target)


def test_oversize_retains_every_reference(host):
    service, registry = host
    refs = [install(registry, name, "Use concise labels. " * 420) for name in ("helper-one", "helper-two")]
    encoded = send(service, _session(service)["session_id"], attached_skills=refs)["turn_context"]
    context = json.loads(encoded)
    assert len(encoded.encode()) <= 12_000
    assert context["notice"] == {"code": "turn_context_truncated"}
    assert context["attachments"] == refs
    assert "advisories" not in context


def test_refusals_before_delivery(host):
    service, registry = host
    ref = install(registry, prose="Keep cohort n=3 and forward measurement 191.25.")
    sid = _session(service)["session_id"]
    payload = {"project_id": PROJECT, "message": MESSAGE, "attached_skills": [ref]}
    with pytest.raises(PiCopilotError, match="advisory prose"):
        service.send_message(sid, **payload)
    (registry.skill_objects / f"{ref['digest']}.md").write_bytes(b"\xff")
    with pytest.raises(PiCopilotError, match="skill_attachment_stale"):
        service.send_message(sid, **payload)
    assert not any(method == "session.prompt" for method, _, _ in service.gateway.calls)
    malformed = {"session_id": sid, "message": MESSAGE, "turn_context": "{"}
    assert sidecar(malformed, malformed=True) == {"error": "pi_turn_context_invalid", "sent": False}
