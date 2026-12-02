"""End-to-end card projection, JS rendering, and typed decision tests for U25.

Verifies with synthetic questions and StudyContexts (no benchmark phrases, no
cross-test-module imports):
1. Generic ``covered_by_default_section`` items project onto the approval card
   and render clearly in EN and ZH without blocking approval.
2. Verifiable ``not_covered`` items expose typed forward options
   (``adopt_default_record_limitation`` decision + ``regenerate_plan`` prefill)
   on the card, and JS event wiring routes clicks cleanly.
3. ``capability_gap`` and unknown-kind stops do NOT offer
   ``adopt_default_record_limitation``.
4. Confirming ``QUESTION_REQUIREMENT_NOT_COVERED`` /
   ``adopt_default_record_limitation`` via ``plan_decisions`` and the
   ``easyicu_confirm_plan_decision`` tool records the confirmation on
   ``StudyContext``, resolves the pending question, and turns the re-judged plan
   approvable with ``adopted_default_with_limitation`` shown on the approval card.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import pytest

from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.orchestration.progressive_planning import (
    question_requirement_outcome,
)
from easyicu.research_agent.orchestration.workflow import human_review_requests_for_plan
from easyicu.research_agent.planning import question_requirements as qr
from easyicu.research_agent.planning.cohort_contract import CohortDefinition
from easyicu.research_agent.planning.question_requirements import (
    QUESTION_REQUIREMENTS_REVIEW_FILENAME,
    QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION,
    QUESTION_REQUIREMENT_APPROVAL_STOPS,
    QuestionRequirement,
    question_requirements_on_plan_under_review,
    write_question_requirements,
)

DEFAULT_HANDLING_CONFIRMATION_KEY = "plan_question_requirement_default_adopted"
DEFAULT_HANDLING_OPTION_ID = "adopt_default_record_limitation"
QUESTION_REQUIREMENT_NOT_COVERED_DECISION = "QUESTION_REQUIREMENT_NOT_COVERED"
UNKNOWN_KIND_REASON = "question_requirement_kind_unknown"
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    ResearchContext,
    UserPreferences,
    VariableRole,
)
from easyicu.webserver import agent_runs, study_contexts
from easyicu.webserver.pi_copilot import plan_decisions, plan_review_progress, tools
from easyicu.webserver.pi_copilot.contracts import (
    AuthorityBinding,
    PiCopilotError,
    PiSessionRecord,
    ToolExecutionContext,
)
from easyicu.webserver.pi_copilot.question_requirement_notes import (
    project_question_requirement_notes,
)
from easyicu.webserver.routes import agent as agent_routes
from tests.support.node import run_node

STATIC = Path(agent_routes.__file__).resolve().parents[1] / "static"


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is unavailable")
    return node


def _render_card(
    notes: Mapping[str, Any],
    next_action_code: str,
    *,
    lang: str = "en",
) -> str:
    script = r"""
global.window = { EU_LANG: process.argv[5] };
const path = require('node:path');
const jsDir = process.argv[1];
require(path.join(jsDir, 'html-escape.js'));
require(path.join(jsDir, 'screens-guided-pi-modules.js'));
require(path.join(jsDir, 'screens-guided-pi-plan-decisions.js'));
require(path.join(jsDir, 'screens-guided-pi-question-requirements.js'));
require(path.join(jsDir, 'screens-guided-pi-confirmation-data.js'));
require(path.join(jsDir, 'screens-guided-pi-confirmation.js'));
require(path.join(jsDir, 'screens-guided-pi-resources.js'));

const notes = JSON.parse(process.argv[2]);
const code = process.argv[3];
const lang = process.argv[5];
const tr = (en, zh) => (lang === 'zh' ? (zh || en) : en);
const esc = window.EU_HTML.esc;
const summary = { run_id: 'run-u25-card', question_requirements: notes };
const workflow = () => ({ next_action_code: code, plan_review_summary: summary });
const owner = window.EasyICU.guidedPi.require('confirmation').create({
  tr,
  esc,
  iconHtml: () => '',
  resourceButton: window.EasyICU.guidedPi.require('resources').create({ esc }).button,
  sessionIsStale: () => false,
  busy: () => false,
  session: () => ({ binding: { run_id: 'run-u25-card' }, archived_child_jobs: [] }),
  workflow,
});
process.stdout.write(owner.workflowConfirmationHtml());
"""
    result = run_node(
        _node(),
        script,
        str((STATIC / "js").resolve()),
        json.dumps(notes),
        next_action_code,
        "unused",
        lang,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout
    return result.stdout


def _review_payload(judged: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        QUESTION_REQUIREMENTS_REVIEW_FILENAME: {
            "schema_version": QUESTION_REQUIREMENTS_REVIEW_SCHEMA_VERSION,
            "plan_sha256": "a" * 64,
            "route": "family_template",
            "judged_on_plan_under_review": True,
            "judged": judged,
            "unstated": [],
        }
    }


def _synthetic_study(
    *, confirmations: dict[str, bool] | None = None
) -> dict[str, Any]:
    return {
        "id": "study-u25-synthetic",
        "title": "Synthetic U25 study",
        "question": (
            "Provide a reproducible analysis evaluating marker_alpha and outcome_beta "
            "and compare biomarker_z across derived subtypes."
        ),
        "outcome": "outcome_beta",
        "primary_exposure": "marker_alpha",
        "execution_concepts": {
            "outcome": "outcome_beta",
            "primary_exposure": "marker_alpha",
        },
        "covariates": ["cov_age"],
        "covariate_selection": "exact",
        "cohort": {"exclude_readmissions": True},
        "confirmations": dict(confirmations or {}),
    }


def test_card_projection_and_rendering_for_generic_default_section_items() -> None:
    design_section = qr.DEFAULT_SECTION_BY_KIND["design_rationale"]
    repro_section = qr.DEFAULT_SECTION_BY_KIND["reproducibility"]
    judged = [
        {
            "id": "r1",
            "kind": "design_rationale",
            "quote": "a literature-grounded study design",
            "concepts": [],
            "disposition": "covered_by_default_section",
            "verified_by_host": True,
            "default_section": design_section,
            "gap": None,
            "gap_verification": None,
            "note": None,
        },
        {
            "id": "r2",
            "kind": "reproducibility",
            "quote": "a reproducible analysis",
            "concepts": [],
            "disposition": "covered_by_default_section",
            "verified_by_host": True,
            "default_section": repro_section,
            "gap": None,
            "gap_verification": None,
            "note": None,
        },
    ]
    notes = project_question_requirement_notes(
        _review_payload(judged), recorded=[QUESTION_REQUIREMENTS_REVIEW_FILENAME]
    )
    assert notes is not None
    assert notes["status"] == "shown"
    assert "forward_decision" not in notes
    assert [item["disposition"] for item in notes["items"]] == [
        "covered_by_default_section",
        "covered_by_default_section",
    ]
    assert notes["items"][0]["source"] == "host_verified"
    assert notes["items"][0]["default_section"] == design_section

    for lang in ("en", "zh"):
        html = _render_card(notes, "operator_plan_approval_required", lang=lang)
        assert "data-gpi-confirm-action" in html
        assert "a literature-grounded study design" in html
        assert "a reproducible analysis" in html
        assert design_section in html
        assert "data-gpi-plan-decision-option=" not in html


def test_not_covered_card_renders_typed_buttons_and_routes_clicks() -> None:
    judged = [
        {
            "id": "r1",
            "kind": "analysis",
            "quote": "compare biomarker_z across derived subtypes",
            "concepts": ["biomarker_z"],
            "disposition": "not_covered",
            "reason_code": QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
            "verified_by_host": True,
            "gap": None,
            "gap_verification": None,
            "note": None,
        }
    ]
    notes = project_question_requirement_notes(
        _review_payload(judged), recorded=[QUESTION_REQUIREMENTS_REVIEW_FILENAME]
    )
    assert notes is not None
    forward = notes.get("forward_decision")
    assert isinstance(forward, dict)
    assert forward["code"] == QUESTION_REQUIREMENT_NOT_COVERED_DECISION
    assert forward["item_ids"] == ["r1"]
    option_ids = [
        opt["option_id"] for opt in forward["decision_context"]["options"]
    ]
    assert option_ids == [DEFAULT_HANDLING_OPTION_ID, "regenerate_plan"]

    for lang in ("en", "zh"):
        html = _render_card(
            notes, QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"], lang=lang
        )
        assert (
            f'data-gpi-plan-decision-code="{QUESTION_REQUIREMENT_NOT_COVERED_DECISION}"'
            in html
        )
        assert (
            f'data-gpi-plan-decision-option="{DEFAULT_HANDLING_OPTION_ID}"' in html
        )
        assert 'data-gpi-plan-decision-prefill="regenerate_plan"' in html
        assert 'data-gpi-composer-prefill="' in html

    # Verify click routing through screens-guided-pi-events.js.
    routing_script = r"""
global.window = { EU_LANG: 'en' };
const path = require('node:path');
const jsDir = process.argv[1];
require(path.join(jsDir, 'html-escape.js'));
require(path.join(jsDir, 'screens-guided-pi-modules.js'));
require(path.join(jsDir, 'screens-guided-pi-events.js'));

let clickHandler = null;
const inputEl = { value: '', focused: false, focus() { this.focused = true; } };
const hostEl = {
  addEventListener(type, fn) { if (type === 'click') clickHandler = fn; },
  querySelector(sel) { return sel === '[data-gpi-input]' ? inputEl : null; },
  querySelectorAll() { return []; },
};
const state = { host: hostEl, session: { session_id: 'synthetic-session' }, draft: '' };
const confirmed = [];
const events = window.EasyICU.guidedPi.require('events').create({
  state,
  projectId: () => 'synthetic-project',
  tr: (en) => en,
  render() {},
  confirmPlanDecision(selection) { confirmed.push(selection); },
  confirmCohortEligibility() {},
  confirmWorkflowAction() {},
  rejectWorkflowAction() {},
  editWorkflow() {},
  authorizeDataSource() {},
  sendText() {},
  COHORT_ELIGIBILITY: { actionFromEvent: () => null },
  DATA_CONSENT: { actionFromEvent: () => null },
  MESSAGE_ACTIONS: { handleClick: () => false, handleSubmit: () => false },
  STARTERS: { actionFromEvent: () => null },
  QUICK_ANSWERS: null, MULTI_DATABASE: null, ACCESS: null, HOST_JOBS: null,
  STUDY_WORKSPACE: null, RUN_OUTCOME: null, ASIDE: null, IDEA_SOURCE: null,
  CONNECT: null, PROVIDER_CONTROL: null, HELP: null, MESSAGE_QUEUE: null,
  EFFORT_MENU: null, RESOURCE_OWNER: null, RUN_FILES: null,
});
// Guided binds the rendered composer to the active conversation before clicks.
events.restoreComposer();
events.wire();
clickHandler({
  target: {
    dataset: {
      gpiPlanDecisionCode: process.argv[2],
      gpiPlanDecisionOption: process.argv[3],
    },
    closest(sel) { return sel === '[data-gpi-plan-decision-option]' ? this : null; },
  },
  preventDefault() {},
});
clickHandler({
  target: {
    dataset: {
      gpiComposerPrefill: 'Regenerate the plan to cover the missing requirement.',
      gpiPlanDecisionCode: process.argv[2],
      gpiPlanDecisionPrefill: 'regenerate_plan',
    },
    closest(sel) { return sel === '[data-gpi-composer-prefill]' ? this : null; },
  },
  preventDefault() {},
});
process.stdout.write(JSON.stringify({ confirmed, inputValue: inputEl.value, focused: inputEl.focused }));
"""
    routed = run_node(
        _node(),
        routing_script,
        str((STATIC / "js").resolve()),
        QUESTION_REQUIREMENT_NOT_COVERED_DECISION,
        DEFAULT_HANDLING_OPTION_ID,
        check=False,
    )
    assert routed.returncode == 0, routed.stderr or routed.stdout
    payload = json.loads(routed.stdout)
    assert payload["confirmed"] == [
        {
            "decision_code": QUESTION_REQUIREMENT_NOT_COVERED_DECISION,
            "option_id": DEFAULT_HANDLING_OPTION_ID,
            "card_sha256": "",
        }
    ]
    assert payload["inputValue"] == "Regenerate the plan to cover the missing requirement."
    assert payload["focused"] is True


def test_capability_gap_and_unknown_kind_do_not_offer_adopt_default() -> None:
    # Contrast control: an actionable not_covered item DOES expose forward_decision.
    actionable_notes = project_question_requirement_notes(
        _review_payload(
            [
                {
                    "id": "r0",
                    "kind": "analysis",
                    "quote": "compare biomarker_z across derived subtypes",
                    "concepts": ["biomarker_z"],
                    "disposition": "not_covered",
                    "reason_code": QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"],
                    "verified_by_host": True,
                    "gap": None,
                    "gap_verification": None,
                    "note": None,
                }
            ]
        ),
        recorded=[QUESTION_REQUIREMENTS_REVIEW_FILENAME],
    )
    assert actionable_notes is not None
    assert isinstance(actionable_notes.get("forward_decision"), dict)

    gap_notes = project_question_requirement_notes(
        _review_payload(
            [
                {
                    "id": "r1",
                    "kind": "benchmark",
                    "quote": "compare against score_ref",
                    "concepts": ["score_ref"],
                    "disposition": "capability_gap",
                    "verified_by_host": True,
                    "gap": {"requirement": "design_element_unsupported"},
                    "gap_verification": "verified",
                    "note": None,
                }
            ]
        ),
        recorded=[QUESTION_REQUIREMENTS_REVIEW_FILENAME],
    )
    assert gap_notes is not None
    # U37: capability_gap receives its own typed capability-gap forward card
    # (capability confirmation / downgrade to analysis-only), never adopt_default.
    gap_forward = gap_notes.get("forward_decision")
    assert isinstance(gap_forward, dict)
    assert gap_forward["code"] == "QUESTION_REQUIREMENT_CAPABILITY_GAP"
    assert DEFAULT_HANDLING_OPTION_ID not in {
        opt["option_id"] for opt in gap_forward["decision_context"]["options"]
    }
    gap_html = _render_card(
        gap_notes, QUESTION_REQUIREMENT_APPROVAL_STOPS["capability_gap"], lang="en"
    )
    assert f'data-gpi-plan-decision-option="{DEFAULT_HANDLING_OPTION_ID}"' not in gap_html
    assert 'data-gpi-plan-decision-code="QUESTION_REQUIREMENT_CAPABILITY_GAP"' in gap_html

    unknown_notes = project_question_requirement_notes(
        _review_payload(
            [
                {
                    "id": "r1",
                    "kind": "custom_unknown_kind",
                    "quote": "perform an unrecognized study check",
                    "concepts": [],
                    "disposition": "not_covered",
                    "reason_code": UNKNOWN_KIND_REASON,
                    "verified_by_host": True,
                    "gap": None,
                    "gap_verification": None,
                    "note": None,
                }
            ]
        ),
        recorded=[QUESTION_REQUIREMENTS_REVIEW_FILENAME],
    )
    assert unknown_notes is not None
    assert unknown_notes["items"][0].get("reason_code") == UNKNOWN_KIND_REASON
    # Every blocking card has a forward action; an unknown kind only gets the
    # non-waiving plan revision, never adopt-default.
    unknown_forward = unknown_notes.get("forward_decision")
    assert isinstance(unknown_forward, dict)
    assert unknown_forward["decision_context"]["options"]
    assert DEFAULT_HANDLING_OPTION_ID not in {
        opt["option_id"] for opt in unknown_forward["decision_context"]["options"]
    }
    unknown_html = _render_card(
        unknown_notes, QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"], lang="en"
    )
    assert f'data-gpi-plan-decision-option="{DEFAULT_HANDLING_OPTION_ID}"' not in unknown_html


@pytest.mark.parametrize("explicit", [False, True], ids=["supporting_unquoted", "supporting_quoted"])
def test_typed_adopt_default_decision_persists_confirmation_and_respects_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit: bool,
) -> None:
    monkeypatch.setattr(
        study_contexts, "_CONFIG_PATH", tmp_path / "cfg" / "study-contexts.json"
    )
    study = _synthetic_study()
    if not explicit:
        study["question"] = study["question"].replace(" and compare biomarker_z across derived subtypes", "")
    stored = study_contexts.upsert_context(study, lifecycle_write=False)

    # 1. Decision context and unresolved status before choice.
    ctx = plan_decisions.plan_decision_context(
        {}, QUESTION_REQUIREMENT_NOT_COVERED_DECISION, study=stored
    )
    assert [opt["option_id"] for opt in ctx["options"]] == [
        DEFAULT_HANDLING_OPTION_ID,
        "regenerate_plan",
    ]
    assert (
        plan_decisions.decision_is_resolved(
            stored, QUESTION_REQUIREMENT_NOT_COVERED_DECISION
        )
        is False
    )
    pending_before = plan_decisions.pending_authorization_questions(
        stored,
        [{"code": QUESTION_REQUIREMENT_NOT_COVERED_DECISION, "question": "Adopt default?"}],
    )
    assert len(pending_before) == 1

    # 2. Prefill-only or unknown options are rejected cleanly by compile_plan_decision.
    for bad_option in ("regenerate_plan", "invalid_option_xyz"):
        with pytest.raises(plan_decisions.PlanDecisionError):
            plan_decisions.compile_plan_decision(
                decision_code=QUESTION_REQUIREMENT_NOT_COVERED_DECISION,
                option_id=bad_option,
                study=stored,
                agent_plan={},
            )

    # 3. Tool path (easyicu_confirm_plan_decision) enforces Configure grant and persists decision.
    run_dir = tmp_path / "project_run"
    run_dir.mkdir()
    (run_dir / "agent_plan.json").write_text(json.dumps({"steps": []}), encoding="utf-8")
    (run_dir / "scientific_plan_review.json").write_text(
        json.dumps(
            {
                "findings": [
                    {
                        "code": QUESTION_REQUIREMENT_NOT_COVERED_DECISION,
                        "requires_user_authorization": True,
                        "message": "Unanswered requirement can adopt default handling.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        tools,
        "list_bound_run_history",
        lambda **_kwargs: [
            {
                "run_id": "run-u25-tool",
                "project_dir": str(run_dir),
                "run_status": "human_review_pending",
                "scientific_configuration_sha256": study_contexts.scientific_configuration_sha256(
                    stored
                ),
            }
        ],
    )
    monkeypatch.setattr(
        tools,
        "research_pipeline_project_root",
        lambda _context_id: tmp_path,
    )
    monkeypatch.setattr(
        plan_review_progress,
        "validate_choice_source",
        lambda _study, _row: None,
    )
    monkeypatch.setattr(
        plan_review_progress,
        "record_choice",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        agent_runs,
        "read_run_review",
        lambda _project_dir: {
            "artifact_payloads": {
                "agent_plan.json": json.loads(
                    (run_dir / "agent_plan.json").read_text(encoding="utf-8")
                ),
                "scientific_plan_review.json": json.loads(
                    (run_dir / "scientific_plan_review.json").read_text(encoding="utf-8")
                ),
            }
        },
    )

    def _tool_ctx(*, granted: tuple[str, ...]) -> ToolExecutionContext:
        session = PiSessionRecord(
            session_id="sess-u25",
            title="Synthetic U25 session",
            binding=AuthorityBinding(
                study_context_id=stored["id"],
                study_revision=int(stored["revision"]),
                run_id="run-u25-tool",
            ),
        )
        return ToolExecutionContext(
            session=session,
            allowed_actions=granted,
        )

    # Without configure grant, tool refuses (returns blocked status).
    blocked = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": QUESTION_REQUIREMENT_NOT_COVERED_DECISION,
            "option_id": DEFAULT_HANDLING_OPTION_ID,
        },
        _tool_ctx(granted=()),
    )
    assert blocked["status"] == "blocked"

    # With configure grant, tool persists the typed confirmation.
    receipt = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": QUESTION_REQUIREMENT_NOT_COVERED_DECISION,
            "option_id": DEFAULT_HANDLING_OPTION_ID,
        },
        _tool_ctx(granted=("configure",)),
    )
    assert receipt["status"] == "ok"
    assert receipt["code"] == "plan_decision_confirmed"
    assert receipt["details"]["decision_code"] == QUESTION_REQUIREMENT_NOT_COVERED_DECISION
    assert receipt["details"]["option_id"] == DEFAULT_HANDLING_OPTION_ID
    assert receipt["details"]["remaining_decision_codes"] == []

    updated = study_contexts.get_context(stored["id"])
    assert updated is not None
    assert updated["confirmations"][DEFAULT_HANDLING_CONFIRMATION_KEY] is True
    assert (
        plan_decisions.decision_is_resolved(
            updated, QUESTION_REQUIREMENT_NOT_COVERED_DECISION
        )
        is True
    )
    assert (
        plan_decisions.pending_authorization_questions(
            updated,
            [{"code": QUESTION_REQUIREMENT_NOT_COVERED_DECISION, "question": "Adopt default?"}],
        )
        == []
    )

    # 4. Rejudge the plan using the persisted confirmation and render its review card.
    question = stored["question"]
    research_context = ResearchContext(
        research_question=question,
        cohort=CohortDescriptor(
            cohort_name="synthetic_u25_cohort",
            database="synthetic_db",
            n_stays=200,
            n_patients=190,
            id_columns=["stay_id", "patient_id"],
            outcome_columns=["outcome_beta"],
        ),
        variables=[
            ConceptDescriptor(
                name="marker_alpha", role=VariableRole.INTERVENTION, dtype="float64"
            ),
            ConceptDescriptor(
                name="outcome_beta", role=VariableRole.OUTCOME, dtype="int64"
            ),
            ConceptDescriptor(
                name="biomarker_z", role=VariableRole.LAB, dtype="float64"
            ),
        ],
        primary_exposure="marker_alpha",
        target_outcome="outcome_beta",
        endpoint=EndpointSpec(
            name="outcome_beta",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=UserPreferences(
            inferred_analysis_family="association_study",
            data_constraints=json.dumps({"confirmations": updated["confirmations"]}),
        ),
    )
    plan = AnalysisPlan(
        research_question=question,
        analysis_type="association_study",
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        steps=[
            AnalysisStep(
                step_id="primary_model",
                intent="Estimate the primary association.",
                method="logistic_regression",
                scientific_action_id="association.logistic_model",
                planned_analysis_role="primary",
                inputs=["marker_alpha", "outcome_beta"],
                expected_outputs=["table:primary_model"],
            )
        ],
    )
    requirements = [
        QuestionRequirement(
            id="r1",
            kind="analysis",
            quote="compare biomarker_z across derived subtypes",
            concepts=["biomarker_z"],
            coverage="plan",
            aim_role="secondary",
        ),
        QuestionRequirement(
            id="r2",
            kind="reproducibility",
            quote="a reproducible analysis",
            coverage="plan",
        ),
    ]
    plan_dir = tmp_path / "plan_after_decision"
    plan_dir.mkdir()
    outcome_findings = question_requirement_outcome(
        context=research_context,
        plan=plan,
        facts=SimpleNamespace(family_template=True, question_requirements=requirements),
        run_dir=plan_dir,
        planning_contract_context="",
    )
    review_findings = question_requirements_on_plan_under_review(
        outcome_findings, plan=plan, run_dir=plan_dir, question=question
    )
    requests = human_review_requests_for_plan(
        findings=review_findings,
        plan=plan,
        require_plan_review=True,
        question=question,
    )
    reason = QUESTION_REQUIREMENT_APPROVAL_STOPS["not_covered"] if explicit else "operator_plan_approval_required"
    assert [req.payload.get("reason") for req in requests] == [reason]

    review_record = json.loads(
        (plan_dir / QUESTION_REQUIREMENTS_REVIEW_FILENAME).read_text(encoding="utf-8")
    )
    review_record["judged_on_plan_under_review"] = True
    notes = project_question_requirement_notes(
        {QUESTION_REQUIREMENTS_REVIEW_FILENAME: review_record},
        recorded=[QUESTION_REQUIREMENTS_REVIEW_FILENAME],
    )
    assert notes is not None
    if explicit:
        options = notes["forward_decision"]["decision_context"]["options"]
        assert [(option["option_id"], option["kind"]) for option in options] == [("regenerate_plan", "prefill")]
    else:
        assert "forward_decision" not in notes
    dispositions = {item["id"]: item["disposition"] for item in notes["items"]}
    assert dispositions == {
        "r1": "not_covered" if explicit else "adopted_default_with_limitation",
        "r2": "covered_by_default_section",
    }
    r1_note = next(item for item in notes["items"] if item["id"] == "r1")
    assert bool(r1_note.get("limitation")) is not explicit

    for lang in ("en", "zh"):
        card_html = _render_card(notes, reason, lang=lang)
        assert "data-gpi-confirm-action" in card_html
        assert ('data-gpi-plan-decision-prefill="regenerate_plan"' in card_html) is explicit
        assert "compare biomarker_z across derived subtypes" in card_html
        assert "a reproducible analysis" in card_html
        assert "data-gpi-plan-decision-option=" not in card_html
