"""Hosted Pi pins use the real attachment store, questionnaire, and native freeze."""

import hashlib
import json

import pytest

from easyicu.extensions import method_attachments
from easyicu.pi_engine.contracts import EngineConfig
from easyicu.pi_engine.review_checkpoint import pending
from easyicu.official_demo_sources import SOURCES
from easyicu.webserver import jobs, study_contexts
from easyicu.webserver.pi_copilot.contracts import PiCopilotError
from tests.support.native_demo_export import _native_demo
from tests.support.offline_pi_sidecar import hosted_pi_sidecar, wait_for_hosted_turn
from tests.support.pi_review_fixtures import DRAFT

_PROJECT = "synthetic-method-pin"
_MESSAGE = "Synthetic pinned method design."
_PIN_FIXTURE = r"""
import { readFileSync } from "node:fs";
const priorFetch = globalThis.fetch;
globalThis.fetch = async (input, init) => {
  const body = JSON.parse(init?.body ?? await input.clone().text());
  const userIndex = body.messages.findLastIndex(m => m.role === "user");
  if (!JSON.stringify(body.messages[userIndex]?.content ?? "").includes("Synthetic pinned method design"))
    return priorFetch(input, init);
  const results = body.messages.slice(userIndex).filter(m => m.role === "tool");
  const spec = JSON.parse(readFileSync(new URL("./freeze.json", import.meta.url), "utf8"));
  const chosen = "pe_methods_describe", wrong = "pe_methods_linear";
  const cp2 = method => ({confirm_point: "study_design", questions: [
    {id: "eligibility_scope", prompt: "Select scope", options: [{value: "adult_icu", label: "Adult ICU"}]},
    {id: "method_tool", prompt: "Select method", options: [{value: method, label: method}]},
  ]});
  const call = (name, args) => ({role: "assistant", tool_calls: [{
    index: 0, id: "pinned_call_" + results.length, type: "function",
    function: {name, arguments: JSON.stringify(args)},
  }]});
  const amended = {...spec, method: {...spec.method, tool: wrong}};
  const expect = (result, marker) => {
    if (!result?.content?.includes(marker)) throw new Error("Unexpected synthetic pin response.");
  };
  let delta;
  if (spec.kind === "confirmatory") {
    const proposed = spec.method.tool;
    const earlier = proposed === "pe_methods_linear" ? "pe_methods_logistic" : "pe_methods_linear";
    const last = results.at(-1)?.content ?? "";
    if (!results.length) delta = call("questionnaire", cp2(proposed));
    else if (last.includes("confirm a method_tool")) delta = call("questionnaire", cp2(earlier));
    else if (last.includes("status: confirmed")) {
      const method = results.length === 1 ? proposed : earlier;
      delta = call("pe_spec_freeze", {...spec, method: {...spec.method, tool: method}});
    } else {
      expect(results.at(-1), "plan_digest");
      delta = {content: "Synthetic pinned design confirmed."};
    }
  } else switch (results.length) {
    case 0: delta = call("questionnaire", cp2(wrong)); break;
    case 1:
      expect(results[0], "confirm a method_tool");
      delta = call("questionnaire", cp2(chosen)); break;
    case 2:
      expect(results[1], "status: confirmed");
      delta = call("pe_spec_freeze", amended); break;
    case 3:
      expect(results[2], "skill_attachment_revised_design_required");
      delta = call("pe_spec_freeze", spec); break;
    case 4:
      expect(results[3], "skill_attachment_revised_design_required");
      delta = call("questionnaire", cp2(chosen)); break;
    case 5:
      expect(results[4], "status: confirmed");
      delta = call("pe_spec_freeze", spec); break;
    case 6:
      expect(results[5], "plan_digest");
      delta = {content: "Synthetic pinned design confirmed."}; break;
    default: throw new Error("Unexpected synthetic call count.");
  }
  const chunk = {id: "pin", object: "chat.completion.chunk", created: 1, model: body.model,
    choices: [{index: 0, delta, finish_reason: delta.tool_calls ? "tool_calls" : "stop"}]};
  return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`,
    {headers: {"Content-Type": "text/event-stream"}});
};
"""


@pytest.fixture
def offline_sidecar(tmp_path, monkeypatch):
    yield from hosted_pi_sidecar(tmp_path, monkeypatch, _PIN_FIXTURE)


def _stage(service, tmp_path, pin, monkeypatch):
    demo, manifest = _native_demo(tmp_path / "demo")
    raw = demo / "patient.csv"
    raw.write_text("patientunitstayid,uniquepid,age\n1,1,40\n2,2,60\n")
    manifest["exported_files"] = [
        {
            "file": raw.name,
            "sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
            "bytes": raw.stat().st_size,
        }
    ]
    (demo / "_manifest.json").write_text(json.dumps(manifest))
    source = next(item for item in SOURCES if item.database == "eicu_demo")
    monkeypatch.setattr(
        "easyicu.pi_engine.tools_data.verified_public_demo_raw",
        lambda path: source if path == demo else None,
    )
    study = study_contexts.upsert_context(
        {
            "title": _PROJECT,
            "data_source": {"path": str(demo), "database": "eicu_demo"},
            "attached_skills": [pin],
        },
        _server_skill_attachments_write=True,
    )
    service.project_store.bind(_PROJECT, study["id"])
    service.set_engine_config(_PROJECT, EngineConfig(engine="pi"))
    session = service.create_session(project_id=_PROJECT, external_llm_opt_in=True)[
        "session"
    ]
    sid = session["session_id"]
    service.authorize_data_source(
        sid, project_id=_PROJECT, action="reuse_project_source"
    )
    return sid


def _complete_review(service, sid, **kwargs):
    job_id = service.send_message(
        sid,
        project_id=_PROJECT,
        message=_MESSAGE,
        message_origin="typed",
        review_mode="interactive",
        **kwargs,
    )["job_id"]
    job = jobs.MANAGER.get(job_id)

    def review_receipt_published():
        if job.status != "running":
            return True
        try:
            return service.engine_run_resource(job_id)[1]["status"] == "paused"
        except json.JSONDecodeError:
            return False
        except PiCopilotError as error:
            if error.code != "pi_run_not_found":
                raise
            return False

    wait_for_hosted_turn(review_receipt_published)
    root, receipt = service.engine_run_resource(job_id)
    assert receipt["status"] == "paused"
    assert not (root / "results/specs/finding.json").exists()
    card = pending(root.parent / ".private" / root.name)
    assert (card["kind"], card["method_tool"]) == ("cohort", "pe_methods_describe")
    decision = {"action": "confirm", "digest": card["digest"]}
    assert service.engine_review(job_id, _PROJECT, decision) == {"error_code": None}
    wait_for_hosted_turn(lambda: job.status != "running")
    assert job.status == "done"
    assert (root / "results/specs/finding.json").is_file()
    return service.engine_run_resource(job_id)[1]


def test_pin_is_confirmed_before_freeze_and_rebound_on_regeneration(
    offline_sidecar, tmp_path, monkeypatch
):
    service = offline_sidecar
    fixture = tmp_path / "node_app/src/model-fixture.mjs"
    (fixture.parent / "freeze.json").write_text(json.dumps(DRAFT))
    pin = method_attachments.builtin_attachment("cohort-characterization-table-one")
    sid = _stage(service, tmp_path, pin, monkeypatch)
    expected = {"attachments": [pin], "method_tool": "pe_methods_describe"}
    receipt = _complete_review(service, sid)
    assert [c["payload"]["method_pin"] for c in receipt["confirmations"]] == [
        expected,
        expected,
    ]
    state = service.gateway.request("session.state", {"session_id": sid})
    target = next(
        row["entry_id"] for row in state["transcript"] if row["role"] == "user"
    )
    with monkeypatch.context() as patch:
        patch.setattr(method_attachments, "METHOD_SKILL_REGISTRY_VERSION", "0.0.0")
        with pytest.raises(PiCopilotError) as stale:
            service.send_message(
                sid,
                project_id=_PROJECT,
                message=_MESSAGE,
                regenerate_user_entry_id=target,
            )
    assert stale.value.code == "skill_attachment_stale"

    request = service.gateway.request

    def stale_snapshot(method, *args, **kwargs):
        response = request(method, *args, **kwargs)
        if method == "session.regenerate.inspect":
            refs = response["study_context_snapshot"]["configuration"][
                "attached_skills"
            ]
            refs[0]["digest"] = "0" * 64
        return response

    with monkeypatch.context() as patch:
        patch.setattr(service.gateway, "request", stale_snapshot)
        patch.setattr(
            service,
            "_restore_regenerate_study_context",
            lambda *_: pytest.fail("A stale method pin reached study restoration"),
        )
        with pytest.raises(PiCopilotError) as stale:
            service.send_message(
                sid,
                project_id=_PROJECT,
                message=_MESSAGE,
                regenerate_user_entry_id=target,
            )
    assert stale.value.code == "skill_attachment_stale"
    assert service.gateway.request("session.state", {"session_id": sid}) == state
    regenerated = _complete_review(service, sid, regenerate_user_entry_id=target)
    assert [c["payload"]["method_pin"] for c in regenerated["confirmations"]] == [
        expected,
        expected,
    ]


def test_regeneration_preserves_confirmed_method_until_design_is_edited(
    offline_sidecar, tmp_path, monkeypatch
):
    service = offline_sidecar
    sid = _stage(
        service,
        tmp_path,
        method_attachments.builtin_attachment("adjusted-association-model"),
        monkeypatch,
    )
    spec = tmp_path / "node_app/src/freeze.json"
    linear, logistic = "pe_methods_linear", "pe_methods_logistic"

    def freeze(proposed_method, message=_MESSAGE, **regeneration):
        draft = DRAFT | {
            "kind": "confirmatory",
            "exposure": {"key": "weight"},
            "method": {
                "tool": proposed_method,
                "arguments": {
                    "table_path": "tables/finding.parquet",
                    "model": {"outcome": "age", "covariates": ["weight"]},
                },
            },
        }
        spec.write_text(json.dumps(draft))
        turn = service.send_message(
            sid,
            project_id=_PROJECT,
            message=message,
            message_origin="typed",
            review_mode="off",
            **regeneration,
        )
        job = jobs.MANAGER.get(turn["job_id"])
        wait_for_hosted_turn(lambda: job.status != "running")
        assert job.status == "done"
        root, receipt = service.engine_run_resource(turn["job_id"])
        confirmed = [
            c["payload"]["method_pin"]["method_tool"] for c in receipt["confirmations"]
        ]
        frozen = json.loads((root / "results/specs/finding.json").read_text())[
            "method"
        ]["tool"]
        return confirmed, frozen

    def target_turn():
        state = service.gateway.request("session.state", {"session_id": sid})
        return next(
            row["entry_id"]
            for row in reversed(state["transcript"])
            if row["role"] == "user"
        )

    assert freeze(linear) == ([linear], linear)
    original = target_turn()
    service.gateway.request("session.dispose", {"session_id": sid})
    assert freeze(logistic, regenerate_user_entry_id=original) == ([linear], linear)
    revised = _MESSAGE + " Use a revised binary outcome design."
    assert freeze(
        logistic,
        revised,
        regenerate_user_entry_id=target_turn(),
        regeneration_intent="user_edited_message",
    ) == ([logistic], logistic)
    assert freeze(linear, revised, regenerate_user_entry_id=target_turn()) == (
        [logistic],
        logistic,
    )


def test_incompatible_builtin_is_refused_before_hosted_turn(
    offline_sidecar, tmp_path, monkeypatch
):
    service = offline_sidecar
    pin = method_attachments.builtin_attachment("restricted-mean-survival-time")
    sid = _stage(service, tmp_path, pin, monkeypatch)
    with pytest.raises(PiCopilotError) as error:
        service.send_message(
            sid, project_id=_PROJECT, message=_MESSAGE, message_origin="typed"
        )
    assert error.value.code == "skill_attachment_pi_incompatible"
    assert service.list_engine_runs(_PROJECT) == []
