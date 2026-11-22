"""Synthetic failing-first tests for U26 webserver stop cards, decisions, and exhaustion receipts.

Covers:
1. Capability-gap confirmation stop projects as a typed user-facing stop/card
   (`plan_decision_pending` / `CAPABILITY_GAP_CONFIRMATION_REQUIRED`) with
   executable forward actions (confirm gap & continue / change question /
   regenerate), works through `plan_decisions`, `easyicu_confirm_plan_decision`,
   `stop_next_actions`, and JS decision/copy owners — never `plan_contract_exhausted`.
2. Exhaustion failure receipt (`diagnostics/research_pipeline_failure.json`)
   persists bounded typed per-attempt reasons (`attempt_reasons`: reason codes,
   field paths, error types, unknown key names, zero raw values) so a 3-attempt
   exhaustion is diagnosable in one read.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from easyicu.research_agent.planning.capability_gap import (
    CapabilityGapCheck,
    capability_gap_confirmation_stop,
    ground_outline_gap,
)
from easyicu.research_agent.planning.family_spec.contract import FamilySpecError
from easyicu.research_agent.planning.progressive_contract import (
    ProgressiveCapabilityGap,
    ProgressivePlanCompileError,
    ProgressivePlanOutline,
)
from easyicu.research_agent.planning.question_requirements import QuestionRequirement
from easyicu.research_agent.providers.mocks import ScriptedMockLLMClient
from easyicu.research_agent.providers.structured_retry import (
    StructuredResponseFailure,
    call_llm_with_structured_retry,
)
from easyicu.webserver import agent_pipeline_runs, stop_next_actions, study_contexts
from easyicu.webserver.pi_copilot import plan_decisions
from easyicu.webserver.pi_copilot.contracts import (
    AuthorityBinding,
    PiCopilotError,
    PiSessionRecord,
)
from easyicu.webserver.pi_copilot.workflow import (
    _enrich_plan_review,
    build_research_workflow_snapshot,
)
from easyicu.webserver.routes import agent as agent_routes
from tests.support.node import run_node

_STATIC = Path(agent_routes.__file__).resolve().parents[1] / "static"


def _synthetic_study() -> dict[str, Any]:
    return {
        "id": "study_synth_u26",
        "revision": 1,
        "question": (
            "Among adult stays, evaluate the association between first-24h "
            "derived severity grade and in-hospital event, plus a multi-site "
            "causal mediation analysis."
        ),
        "purpose": "Evaluate derived severity grade association.",
        "data_source": {"database": "miiv"},
        "cohort": {"preset": "all_icu"},
        "outcome": "In-hospital event (death)",
        "primary_exposure": "First-24h derived severity grade",
        "time_window": {"hours": 24, "anchor": "icu_admission"},
        "analysis_design": {
            "analysis_family": "association_study",
            "analysis_unit": "icu_stay",
            "variance_estimator": "model_based",
        },
        "execution_concepts": {
            "primary_exposure": "grade_flag",
            "outcome": "death",
            "covariates": ["age", "sex"],
        },
        "covariates": ["age", "sex"],
        "covariate_selection": "exact",
        "covariate_authority": "user",
        "confirmations": {},
        "sensitivity_specs": [],
    }


def _capability_gap_confirmation_error(question: str) -> ProgressivePlanCompileError:
    outline = ProgressivePlanOutline(
        analysis_type="association_study",
        cohort_objective="Evaluate derived severity grade association.",
        steps=[],
        capability_gap="design_element_unsupported",
        capability_gap_quote="multi-site causal mediation analysis",
        rationale="Multi-site causal mediation is not offered by any executable family.",
    )
    grounded, source = ground_outline_gap(outline, SimpleNamespace(research_question=question))
    assert grounded and source is not None
    return capability_gap_confirmation_stop(
        ProgressiveCapabilityGap(requirement="design_element_unsupported", element="analysis"),
        CapabilityGapCheck("unverifiable", "the host has no typed evidence about design_element_unsupported"),
        path="question_requirements[0].gap",
        rationale=outline.rationale,
        question_source=source,
    )


def test_capability_gap_confirmation_projects_user_card_with_forward_actions_and_never_exhausts(
    tmp_path: Path,
) -> None:
    study = _synthetic_study()
    stop = _capability_gap_confirmation_error(study["question"])

    code = agent_pipeline_runs._pipeline_failure_code(stop)
    assert code == "research_pipeline_progressive_compile_failed"
    assert code != "research_pipeline_plan_contract_exhausted"

    agent_pipeline_runs._record_pipeline_failure(
        wrapper_dir=tmp_path,
        study=study,
        provider={},
        exc=stop,
        code=code,
        execution_retry_id=None,
    )

    manifest = json.loads((tmp_path / "source_run_manifest.json").read_text(encoding="utf-8"))
    gate = json.loads((tmp_path / "quality_gate.json").read_text(encoding="utf-8"))["gate"]
    diagnostic = json.loads(
        (tmp_path / "diagnostics" / "research_pipeline_failure.json").read_text(encoding="utf-8")
    )

    assert manifest["status"] == "plan_decision_pending"
    assert gate["reason"] == "plan_scientific_changes_required"
    assert gate["detail"]["reason_code"] == "progressive_capability_gap_confirmation_required"
    assert gate["detail"]["cause_code"] == "design_element_unsupported"
    assert diagnostic["capability_gap"]["requirement"] == "design_element_unsupported"

    card = manifest["plan_decision"]
    assert card["decision_code"] == "CAPABILITY_GAP_CONFIRMATION_REQUIRED"
    assert len(card["card_sha256"]) == 64
    option_ids = [opt["option_id"] for opt in card["options"]]
    assert option_ids == [
        "confirm_capability_gap_continue",
        "change_research_question",
        "regenerate_plan",
    ]
    assert [opt["kind"] for opt in card["options"]] == ["decision", "prefill", "prefill"]

    # Workflow enrichment surfaces the card in plan_review_summary.authorization_questions.
    run = {
        "run_id": "synthetic_gap_run",
        "run_type": "full",
        "engine": "easyicu.research_agent.pipeline",
        "run_status": "plan_decision_pending",
        "gate_status": "blocked",
        "gate_reason": "plan_scientific_changes_required",
        "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(study),
        "artifact_names": ["source_run_manifest.json", "quality_gate.json"],
    }
    snapshot = build_research_workflow_snapshot(
        study=study,
        active_export_present=True,
        active_job=None,
        latest_run=run,
    )
    enriched = _enrich_plan_review(
        snapshot,
        study=study,
        review={"artifact_payloads": {"source_run_manifest.json": manifest}},
    )
    assert enriched.next_action_code == "plan_scientific_changes_required"
    assert enriched.plan_execution_ready is False
    (question,) = enriched.plan_review_summary["authorization_questions"]
    assert question["code"] == "CAPABILITY_GAP_CONFIRMATION_REQUIRED"
    assert question["requires_user_authorization"] is True
    assert [opt["option_id"] for opt in question["decision_context"]["options"]] == option_ids

    # stop_next_actions also projects executable forward actions for this stop detail.
    stop_actions = stop_next_actions.next_actions_for_stop(
        "research_pipeline_progressive_compile_failed",
        {
            "reason_code": "progressive_capability_gap_confirmation_required",
            "cause_code": "design_element_unsupported",
            "element": "analysis",
        },
    )
    assert [action.kind for action in stop_actions] == [
        "rerun_without_element",
        "edit_plan",
        "edit_plan",
    ]
    assert stop_actions[1].params.change_question is True
    assert stop_actions[2].params.change_question is None


def test_capability_gap_decision_compiles_and_records_via_service_and_chat_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from easyicu.webserver.pi_copilot import service as service_module

    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    study = _synthetic_study()
    study.pop("revision")
    saved = study_contexts.upsert_context(study)

    stop = _capability_gap_confirmation_error(saved["question"])
    run_dir = tmp_path / "run_gap"
    run_dir.mkdir()
    agent_pipeline_runs._record_pipeline_failure(
        wrapper_dir=run_dir,
        study=saved,
        provider={},
        exc=stop,
        code=agent_pipeline_runs._pipeline_failure_code(stop),
        execution_retry_id=None,
    )
    manifest = json.loads((run_dir / "source_run_manifest.json").read_text(encoding="utf-8"))
    card = manifest["plan_decision"]

    assert not plan_decisions.decision_is_resolved(saved, "CAPABILITY_GAP_CONFIRMATION_REQUIRED")
    compiled = plan_decisions.compile_plan_decision(
        decision_code="CAPABILITY_GAP_CONFIRMATION_REQUIRED",
        option_id="confirm_capability_gap_continue",
        study=saved,
        agent_plan={},
        decision_card=card,
        card_sha256=card["card_sha256"],
    )
    assert compiled.next_action == "replan"
    assert compiled.patch["confirmations"]["plan_capability_gap_confirmed"] is True

    # Confirm through PiCopilotService.confirm_plan_decision (same owner used by easyicu_confirm_plan_decision).
    run_row = {
        "run_id": "run_gap",
        "project_dir": str(run_dir),
        "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(saved),
    }
    service = service_module.PiCopilotService.__new__(service_module.PiCopilotService)
    record = PiSessionRecord(
        session_id="sess_u26",
        project_id="proj_u26",
        binding=AuthorityBinding(
            study_context_id=saved["id"],
            study_revision=saved["revision"],
            run_id=run_row["run_id"],
        ),
    )
    monkeypatch.setattr(service, "_scoped_record", lambda *a, **kw: record)
    monkeypatch.setattr(service, "_stale_details", lambda *a: {})
    monkeypatch.setattr(service, "_save_record", lambda *a: None)
    monkeypatch.setattr(service_module, "list_bound_run_history", lambda **kw: [run_row])
    monkeypatch.setattr(service_module, "research_pipeline_project_root", lambda *a: tmp_path)
    monkeypatch.setattr(
        service_module.agent_runs,
        "read_run_review",
        lambda *a: {"artifact_payloads": {"source_run_manifest.json": manifest}},
    )

    # Stale/tampered card digest is rejected.
    with pytest.raises(PiCopilotError):
        service.confirm_plan_decision(
            record.session_id,
            project_id=record.project_id,
            decision_code="CAPABILITY_GAP_CONFIRMATION_REQUIRED",
            option_id="confirm_capability_gap_continue",
            expected_revision=saved["revision"],
            run_id=run_row["run_id"],
            card_sha256="0" * 64,
        )

    receipt = service.confirm_plan_decision(
        record.session_id,
        project_id=record.project_id,
        decision_code="CAPABILITY_GAP_CONFIRMATION_REQUIRED",
        option_id="confirm_capability_gap_continue",
        expected_revision=saved["revision"],
        run_id=run_row["run_id"],
        card_sha256=card["card_sha256"],
    )
    assert receipt["next_action"] == "replan"
    updated = study_contexts.get_context(saved["id"])
    assert updated["confirmations"]["plan_capability_gap_confirmed"] is True
    assert plan_decisions.decision_is_resolved(updated, "CAPABILITY_GAP_CONFIRMATION_REQUIRED")


@pytest.mark.requires_node
def test_js_siblings_render_capability_gap_confirmation_options_and_copy() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    context = plan_decisions.plan_decision_context(
        {}, "CAPABILITY_GAP_CONFIRMATION_REQUIRED", _synthetic_study()
    )
    item = {
        "code": "CAPABILITY_GAP_CONFIRMATION_REQUIRED",
        "requires_user_authorization": True,
        "decision_context": {**context, "card_sha256": "a" * 64},
    }
    script = r"""
const path = require('node:path');
const staticJs = process.argv[1];
const item = JSON.parse(process.argv[2]);
const out = {};
for (const lang of ['en', 'zh']) {
  for (const key of Object.keys(require.cache)) delete require.cache[key];
  global.window = { EU_LANG: lang };
  require(path.join(staticJs, 'html-escape.js'));
  require(path.join(staticJs, 'screens-guided-pi-modules.js'));
  require(path.join(staticJs, 'screens-guided-pi-plan-decisions.js'));
  require(path.join(staticJs, 'screens-guided-pi-confirmation-data.js'));
  require(path.join(staticJs, 'screens-guided-pi-error-text.js'));
  const tr = (en, zh) => (lang === 'zh' ? zh : en);
  const esc = window.EU_HTML.esc;
  const planDecisions = window.EasyICU.guidedPi.require('planDecisions');
  const confData = window.EasyICU.guidedPi.require('confirmationData').create({
    tr, esc, iconHtml: () => '', resourceButton: () => '', session: () => ({}), workflow: () => ({}), busy: () => false,
  });
  const errOwner = window.EasyICU.guidedPi.require('errorText').create({ tr, staticPreview: () => false });
  out[lang] = {
    optionsHtml: planDecisions.optionsHtml(item, { tr, esc }),
    questionText: confData.localizedAuthorizationQuestion(item),
    stopCopy: errOwner.runFailureText('research_pipeline_progressive_compile_failed', {
      code: 'progressive_capability_gap_confirmation_required',
      cause: 'design_element_unsupported',
    }),
  };
}
process.stdout.write(JSON.stringify(out));
"""
    result = run_node(node, script, str(_STATIC / "js"), json.dumps(item), check=False)
    assert result.returncode == 0, result.stderr or result.stdout
    rendered = json.loads(result.stdout)
    for lang in ("en", "zh"):
        html = rendered[lang]["optionsHtml"]
        assert 'data-gpi-plan-decision-code="CAPABILITY_GAP_CONFIRMATION_REQUIRED"' in html
        assert 'data-gpi-plan-decision-option="confirm_capability_gap_continue"' in html
        assert 'data-gpi-plan-decision-prefill="change_research_question"' in html
        assert 'data-gpi-plan-decision-prefill="regenerate_plan"' in html
        assert rendered[lang]["questionText"] != "CAPABILITY_GAP_CONFIRMATION_REQUIRED"
        assert rendered[lang]["stopCopy"]
        assert "progressive_capability_gap_confirmation_required" not in rendered[lang]["stopCopy"]


def test_exhaustion_failure_receipt_persists_bounded_typed_per_attempt_reasons_without_values(
    tmp_path: Path,
) -> None:
    """A 3-attempt exhaustion receipt must expose per-attempt reason_code,
    field_paths, error_types, and unknown_keys in one read, with zero private values.
    """

    sentinel = "PRIVATE_PATIENT_TEXT_SENTINEL_999"

    def parser(raw: str) -> dict[str, Any]:
        payload = json.loads(raw)
        kind = payload["mode"]
        if kind == "extra_key":
            QuestionRequirement.model_validate(
                {
                    "id": "r1",
                    "kind": "analysis",
                    "quote": sentinel,
                    "concepts": ["age"],
                    "coverage": "plan",
                    "invented_row_key": sentinel,
                }
            )
        if kind == "bad_clauses":
            QuestionRequirement.model_validate(
                {
                    "id": "r1",
                    "kind": "estimand",
                    "quote": sentinel,
                    "concepts": ["age"],
                    "coverage": "plan",
                    "clauses": [sentinel],
                }
            )
        raise FamilySpecError(
            "question_requirement_quote_not_in_question",
            f"question_requirements[1].quote: {sentinel!r} does not match a question span.",
            path="question_requirements[1].quote",
        )

    llm = ScriptedMockLLMClient(
        [
            json.dumps({"mode": "extra_key"}),
            json.dumps({"mode": "bad_clauses"}),
            json.dumps({"mode": "bad_quote"}),
        ]
    )
    with pytest.raises(StructuredResponseFailure) as exhausted:
        call_llm_with_structured_retry(llm, [], parser=parser, max_retries=2, role="family_spec_planner")

    code = agent_pipeline_runs._pipeline_failure_code(exhausted.value)
    assert code == "research_pipeline_plan_contract_exhausted"
    rel = agent_pipeline_runs._write_pipeline_failure_diagnostic(
        wrapper_dir=tmp_path,
        exc=exhausted.value,
        code=code,
    )
    assert rel is not None
    raw_text = (tmp_path / rel).read_text(encoding="utf-8")
    assert sentinel not in raw_text

    receipt = json.loads(raw_text)
    reasons = receipt["attempt_reasons"]
    assert len(reasons) == 3

    assert reasons[0]["attempt"] == 1
    assert reasons[0]["error_types"] == ["extra_forbidden"]
    assert reasons[0]["unknown_keys"] == ["invented_row_key"]

    assert reasons[1]["attempt"] == 2
    assert reasons[1]["reason_code"] == "question_requirement_clauses_invalid"
    assert reasons[1]["field_paths"] == ["clauses"]
    assert reasons[1]["error_types"] == ["value_error"]

    assert reasons[2]["attempt"] == 3
    assert reasons[2]["reason_code"] == "question_requirement_quote_not_in_question"
    assert reasons[2]["field_paths"] == ["question_requirements.1.quote"]
    assert reasons[2]["error_types"] == ["value_error"]
