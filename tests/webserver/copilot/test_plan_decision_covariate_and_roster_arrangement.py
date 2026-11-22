"""Failing-first tests for roster/covariate arrangement & operationalization decisions via chat + card (U23).

Uses synthetic variable names only (no benchmark names or private tables):
- (c) Arrangement question between two related columns exposes typed decision options,
      the chat tool `easyicu_confirm_plan_decision` records the exact same choice through
      the shared plan_decisions owner, the card clears, and the plan judgement consumes
      the recorded decision so the plan becomes approvable.
- (d) Ambiguous or mismatched chat answers record nothing and do not spend the Configure grant.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from easyicu.research_agent.contracts.model_terms import ModelTermSpec
from easyicu.research_agent.planning.cohort_contract import CohortDefinition
from easyicu.research_agent.planning.design_selection import (
    ResearchDesignCandidate,
    ResearchDesignSelection,
)
from easyicu.research_agent.planning.question_requirements import (
    EXPOSURE_DECISION_REASON,
    ExposureArrangementDecision,
    QuestionRequirement,
    judge_question_requirements,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    EndpointSpec,
    PlannedModelRequirement,
)
from easyicu.webserver import study_contexts
from easyicu.webserver.pi_copilot import plan_decisions, plan_review_progress, tools
from easyicu.webserver.pi_copilot.contracts import (
    AuthorityBinding,
    PiSessionRecord,
    ToolExecutionContext,
)
from easyicu.webserver.pi_copilot.run_authority import research_pipeline_project_root


_FIRST_COL = "legacy_organ_marker"
_SECOND_COL = "updated_organ_score"
_OUTCOME_COL = "syn_event_flag"
_COV_COL = "syn_baseline_age"


def _setup_study_and_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    run_id: str = "run_u23_arrangement_01",
    study_id: str = "study-u23-arrangement",
    extra_study: dict[str, Any] | None = None,
    question_requirements_review: dict[str, Any] | None = None,
    quality_gate: dict[str, Any] | None = None,
    include_agent_plan: bool = True,
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    state_root = tmp_path / "state"
    state_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(study_contexts, "_CONFIG_PATH", state_root / "contexts.json")
    monkeypatch.setattr(
        plan_review_progress.state_paths,
        "state_root",
        lambda: state_root,
    )
    project_root = state_root / "runs" / study_id
    monkeypatch.setattr(
        tools,
        "research_pipeline_project_root",
        lambda _study_id=None: project_root,
    )

    study = study_contexts.upsert_context(
        {
            "id": study_id,
            "question": f"Assess the association of {_FIRST_COL} and {_SECOND_COL} with {_OUTCOME_COL}.",
            "primary_exposure": _FIRST_COL,
            "outcome": _OUTCOME_COL,
            "covariates": [_COV_COL],
            "covariate_selection": "exact",
            "covariate_authority": "user",
            "covariate_rationales": {
                _COV_COL: "Baseline demographic confounder measured before admission.",
            },
            "covariate_temporal_roles": {_COV_COL: "baseline_static"},
            "covariate_operationalizations": {_COV_COL: _COV_COL},
            "execution_concepts": {
                "primary_exposure": _FIRST_COL,
                "outcome": _OUTCOME_COL,
                "covariates": [_COV_COL],
            },
            **(extra_study or {}),
        },
        active=True,
    )
    digest = study_contexts.scientific_configuration_sha256(study)
    run_dir = project_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    artifact_payloads: dict[str, Any] = {
        "scientific_plan_review.json": {
            "status": "changes_required",
            "findings": [],
        },
    }
    if include_agent_plan:
        artifact_payloads["agent_plan.json"] = {
            "design_selection": {
                "candidates": [
                    {
                        "design_id": "synthetic_adjusted_association",
                        "disposition": "selected",
                    }
                ]
            },
            "steps": [
                {
                    "step_id": "primary_fit",
                    "model_requirements": [
                        {
                            "analysis_role": "primary",
                            "exposure_source": _FIRST_COL,
                            "outcome": _OUTCOME_COL,
                            "covariates": [_COV_COL],
                        }
                    ],
                }
            ],
        }
    if question_requirements_review is not None:
        artifact_payloads["question_requirements_review.json"] = question_requirements_review
    if quality_gate is not None:
        artifact_payloads["quality_gate.json"] = quality_gate

    row = {
        "run_id": run_id,
        "study_id": study_id,
        "project_dir": str(run_dir),
        "scientific_configuration_sha256": digest,
        "run_status": "human_review_pending" if include_agent_plan else "failed",
    }
    monkeypatch.setattr(
        tools,
        "list_bound_run_history",
        lambda **_kwargs: [row],
    )
    monkeypatch.setattr(
        tools.agent_runs,
        "read_run_review",
        lambda _project_dir: {"ok": True, "artifact_payloads": artifact_payloads},
    )
    return study, run_dir, artifact_payloads


def _tool_context(
    study: dict[str, Any],
    *,
    run_id: str,
    user_message: str,
    allowed_actions: tuple[str, ...] = ("configure",),
) -> ToolExecutionContext:
    record = PiSessionRecord(
        session_id="sess-u23",
        project_id=str(study["id"]),
        agent_mode="research",
        binding=AuthorityBinding(
            study_context_id=str(study["id"]),
            study_revision=int(study["revision"]),
            run_id=run_id,
        ),
    )
    return ToolExecutionContext(
        session=record,
        user_message=user_message,
        allowed_actions=set(allowed_actions),
    )


def _question_requirements_payload() -> dict[str, Any]:
    return {
        "schema_version": "easyicu.question_requirements_review/1",
        "judged_on_plan_under_review": True,
        "judged": [
            {
                "id": "r1",
                "kind": "analysis",
                "quote": f"Assess the association of {_FIRST_COL} and {_SECOND_COL} with {_OUTCOME_COL}.",
                "concepts": [_FIRST_COL, _SECOND_COL, _OUTCOME_COL],
                "disposition": "not_covered",
                "reason_code": "question_named_exposure_choice_required",
                "verified_by_host": True,
                "exposure_choice": {
                    "primary_exposure": _FIRST_COL,
                    "additional_exposures": [_SECOND_COL],
                    "options": ["analyse_both", "primary_and_secondary", "only_primary"],
                    "question": "Analyse both, keep the current primary and the other secondary, or analyse only the current primary?",
                },
            }
        ],
        "unstated": [],
    }


def _two_exposure_plan(*, include_second: bool) -> AnalysisPlan:
    steps = [
        AnalysisStep(
            step_id="step_primary_first",
            planned_analysis_role="primary",
            intent=f"Model {_FIRST_COL} against {_OUTCOME_COL}.",
            method="adjusted_association_models",
            inputs=[_FIRST_COL, _OUTCOME_COL, _COV_COL],
            expected_outputs=["table:adjusted_association_estimates"],
            model_requirements=[
                PlannedModelRequirement(
                    requirement_id="req_first",
                    analysis_role="primary",
                    exposure_source=_FIRST_COL,
                    outcome=_OUTCOME_COL,
                    outcome_type="binary",
                    method_family="statsmodels_glm_binomial",
                    analysis_set="source_aware",
                    covariates=[_COV_COL],
                    required_for_step_success=True,
                    model_terms=[
                        ModelTermSpec(
                            name=_FIRST_COL,
                            role="exposure",
                            coding="continuous",
                            transform="identity",
                        ),
                        ModelTermSpec(
                            name=_COV_COL,
                            role="covariate",
                            coding="continuous",
                            transform="identity",
                        ),
                    ],
                )
            ],
        )
    ]
    if include_second:
        steps.append(
            AnalysisStep(
                step_id="step_secondary_second",
                planned_analysis_role="sensitivity",
                intent=f"Model {_SECOND_COL} against {_OUTCOME_COL}.",
                method="adjusted_association_models",
                inputs=[_SECOND_COL, _OUTCOME_COL, _COV_COL],
                expected_outputs=["table:adjusted_association_estimates"],
                model_requirements=[
                    PlannedModelRequirement(
                        requirement_id="req_second",
                        analysis_role="sensitivity",
                        exposure_source=_SECOND_COL,
                        outcome=_OUTCOME_COL,
                        outcome_type="binary",
                        method_family="statsmodels_glm_binomial",
                        analysis_set="source_aware",
                        covariates=[_COV_COL],
                        required_for_step_success=True,
                        model_terms=[
                            ModelTermSpec(
                                name=_SECOND_COL,
                                role="exposure",
                                coding="continuous",
                                transform="identity",
                            ),
                            ModelTermSpec(
                                name=_COV_COL,
                                role="covariate",
                                coding="continuous",
                                transform="identity",
                            ),
                        ],
                    )
                ],
            )
        )
    return AnalysisPlan(
        research_question=f"Assess the association of {_FIRST_COL} and {_SECOND_COL} with {_OUTCOME_COL}.",
        analysis_type="association_study",
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        design_selection=ResearchDesignSelection(
            execution_tier="article",
            claim_ceiling="analysis_only",
            candidates=[
                ResearchDesignCandidate(
                    design_id="synthetic_adjusted_association",
                    disposition="selected",
                    decision_reason="Matches the stated association question.",
                    estimand="Adjusted odds ratio",
                    time_zero="ICU admission",
                    observation_window="Whole hospital stay",
                    analysis_type="association_study",
                    primary_method="adjusted_logit",
                    required_variables=[_FIRST_COL, _OUTCOME_COL, _COV_COL],
                    assumptions=["Baseline covariates precede exposure."],
                    novelty_positioning="Synthetic arrangement test study.",
                    figure_role="Primary adjusted effect plot.",
                    supports="Adjusted association.",
                    cannot_prove="Causal effect.",
                    reviewable_plan=[
                        "One row per synthetic stay.",
                        f"Evaluate {_FIRST_COL} and {_SECOND_COL}.",
                        f"Binary endpoint {_OUTCOME_COL}.",
                        f"Adjusted logistic regression with {_COV_COL}.",
                    ],
                ),
                ResearchDesignCandidate(
                    design_id="synthetic_crude_comparator",
                    disposition="rejected",
                    decision_reason="Omits baseline adjustment.",
                    estimand="Unadjusted odds ratio",
                    time_zero="ICU admission",
                    observation_window="Whole hospital stay",
                    analysis_type="association_study",
                    primary_method="unadjusted_logit",
                    required_variables=[_FIRST_COL, _OUTCOME_COL],
                    assumptions=["No confounding."],
                    novelty_positioning="Comparator.",
                    figure_role="Crude plot.",
                    supports="Crude contrast.",
                    cannot_prove="Adjusted association.",
                ),
            ],
        ),
        steps=steps,
    )


def test_roster_arrangement_typed_options_chat_tool_clears_card_and_plan_becomes_approvable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    study, _run_dir, payloads = _setup_study_and_run(
        tmp_path,
        monkeypatch,
        question_requirements_review=_question_requirements_payload(),
    )

    question = plan_decisions.pending_roster_arrangement_question(study, payloads)
    assert question is not None
    assert question["code"] == plan_decisions.ROSTER_ARRANGEMENT_DECISION
    options = question["decision_context"]["options"]
    option_ids = [row["option_id"] for row in options]
    assert option_ids == [
        "analyse_both",
        "primary_and_secondary",
        "use_first_only",
        "use_second_only",
    ]
    assert all(row["kind"] == "decision" for row in options)
    assert question["decision_context"]["primary_column"] == _FIRST_COL
    assert question["decision_context"]["additional_columns"] == [_SECOND_COL]

    # Chat tool records the typed choice through the same U12 mechanism.
    ctx = _tool_context(
        study,
        run_id="run_u23_arrangement_01",
        user_message="analyse both",
    )
    result = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": plan_decisions.ROSTER_ARRANGEMENT_DECISION,
            "option_id": "analyse_both",
            "card_sha256": question["decision_context"]["card_sha256"],
        },
        ctx,
    )

    assert result["status"] == "ok"
    assert result["code"] == "plan_decision_confirmed"
    assert result["details"]["decision_code"] == plan_decisions.ROSTER_ARRANGEMENT_DECISION
    assert result["details"]["option_id"] == "analyse_both"
    assert result["details"]["rebind_required"] is True
    assert result["details"]["host_rebind_after_turn"] is True

    updated = study_contexts.get_context(study["id"])
    assert updated is not None
    assert updated["revision"] == study["revision"] + 1
    assert updated["confirmations"]["plan_roster_arrangement_analyse_both"] is True
    assert updated["confirmations"]["plan_roster_arrangement_use_first_only"] is False
    assert updated["confirmations"]["plan_roster_arrangement_use_second_only"] is False

    # Card clears once the typed decision is recorded.
    assert plan_decisions.decision_is_resolved(updated, plan_decisions.ROSTER_ARRANGEMENT_DECISION) is True
    assert plan_decisions.pending_authorization_questions(updated, [question]) == []
    assert plan_decisions.pending_roster_arrangement_question(updated, payloads) is None

    # Plan judgement consumes the recorded decision and becomes approvable.
    recorded = plan_decisions.recorded_roster_arrangement_decision(
        updated,
        primary=_FIRST_COL,
        additional=(_SECOND_COL,),
        source_run_id="run_u23_arrangement_01",
    )
    assert recorded is not None
    decision_model = ExposureArrangementDecision.model_validate(recorded)
    assert decision_model.option == "analyse_both"

    req = QuestionRequirement(
        id="r1",
        kind="analysis",
        quote=f"Assess the association of {_FIRST_COL} and {_SECOND_COL} with {_OUTCOME_COL}.",
        concepts=[_FIRST_COL, _SECOND_COL, _OUTCOME_COL],
        coverage="needs_choice",
        analysis_exposures=[_FIRST_COL, _SECOND_COL],
    )
    judged = judge_question_requirements(
        [req],
        plan=_two_exposure_plan(include_second=True),
        family_template=False,
        relatives=lambda col: frozenset({col}),
        check_gap=lambda _gap: ("unverifiable", ""),
        sealed=[_FIRST_COL, _OUTCOME_COL],
        decisions=[decision_model],
    )
    assert len(judged) == 1
    assert judged[0].disposition == "covered"
    assert judged[0].reason_code == EXPOSURE_DECISION_REASON
    assert judged[0].exposure_choice is None


def test_roster_arrangement_use_second_only_updates_primary_and_clears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    study, _run_dir, payloads = _setup_study_and_run(
        tmp_path,
        monkeypatch,
        question_requirements_review=_question_requirements_payload(),
    )
    question = plan_decisions.pending_roster_arrangement_question(study, payloads)
    assert question is not None

    ctx = _tool_context(
        study,
        run_id="run_u23_arrangement_01",
        user_message=f"Use {_SECOND_COL} only",
    )
    result = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": plan_decisions.ROSTER_ARRANGEMENT_DECISION,
            "option_id": "use_second_only",
            "card_sha256": question["decision_context"]["card_sha256"],
        },
        ctx,
    )
    assert result["status"] == "ok"
    updated = study_contexts.get_context(study["id"])
    assert updated is not None
    assert updated["execution_concepts"]["primary_exposure"] == _SECOND_COL
    assert updated["confirmations"]["plan_roster_arrangement_use_second_only"] is True
    assert plan_decisions.pending_roster_arrangement_question(updated, payloads) is None

    recorded = plan_decisions.recorded_roster_arrangement_decision(
        updated,
        primary=_FIRST_COL,
        additional=(_SECOND_COL,),
        source_run_id="run_u23_arrangement_01",
    )
    assert recorded is not None
    assert recorded["option"] == "only_primary"
    assert recorded["primary"] == _SECOND_COL
    assert recorded["additional"] == [_FIRST_COL]


@pytest.mark.parametrize(
    "ambiguous_reply",
    [
        "ok",
        "sounds good",
        "either one is fine with me",
        "analyse both or maybe just use the first only",
        "都可以，你决定吧",
        "好",
    ],
)
def test_ambiguous_chat_answer_records_nothing_and_preserves_configure_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ambiguous_reply: str,
) -> None:
    study, _run_dir, payloads = _setup_study_and_run(
        tmp_path,
        monkeypatch,
        question_requirements_review=_question_requirements_payload(),
    )
    question = plan_decisions.pending_roster_arrangement_question(study, payloads)
    assert question is not None
    assert (
        plan_decisions.match_roster_arrangement_chat_reply(
            ambiguous_reply,
            primary=_FIRST_COL,
            additional=(_SECOND_COL,),
        )
        is None
    )

    ctx = _tool_context(
        study,
        run_id="run_u23_arrangement_01",
        user_message=ambiguous_reply,
    )
    result = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": plan_decisions.ROSTER_ARRANGEMENT_DECISION,
            "option_id": "analyse_both",
            "card_sha256": question["decision_context"]["card_sha256"],
        },
        ctx,
    )

    assert result["status"] == "blocked"
    assert result["code"] == "plan_decision_reply_ambiguous"
    after = study_contexts.get_context(study["id"])
    assert after is not None
    assert after["revision"] == study["revision"]
    assert after["confirmations"] == study["confirmations"]
    assert plan_decisions.pending_roster_arrangement_question(after, payloads) is not None
    assert ctx.grant.consume_once("configure") == "granted"


def test_mismatched_chat_answer_and_unknown_option_record_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    study, _run_dir, payloads = _setup_study_and_run(
        tmp_path,
        monkeypatch,
        question_requirements_review=_question_requirements_payload(),
    )
    question = plan_decisions.pending_roster_arrangement_question(study, payloads)
    assert question is not None

    # User asked for first only, model tries to record analyse_both -> refused!
    ctx_mismatch = _tool_context(
        study,
        run_id="run_u23_arrangement_01",
        user_message="use the first only",
    )
    res_mismatch = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": plan_decisions.ROSTER_ARRANGEMENT_DECISION,
            "option_id": "analyse_both",
            "card_sha256": question["decision_context"]["card_sha256"],
        },
        ctx_mismatch,
    )
    assert res_mismatch["status"] == "blocked"
    assert res_mismatch["code"] == "plan_decision_reply_mismatch"

    # Unknown option_id -> refused!
    ctx_unknown = _tool_context(
        study,
        run_id="run_u23_arrangement_01",
        user_message="",
    )
    res_unknown = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": plan_decisions.ROSTER_ARRANGEMENT_DECISION,
            "option_id": "both_or_neither",
            "card_sha256": question["decision_context"]["card_sha256"],
        },
        ctx_unknown,
    )
    assert res_unknown["status"] == "blocked"
    assert res_unknown["code"] == "plan_decision_option_unknown"

    after = study_contexts.get_context(study["id"])
    assert after is not None
    assert after["revision"] == study["revision"]
    assert after["confirmations"] == study["confirmations"]


def test_covariate_operationalization_stop_card_can_be_resolved_via_confirm_plan_decision_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = plan_decisions.build_covariate_operationalization_decision_card(
        missing_covariates=["syn_panel"],
        candidate_columns={"syn_panel": ["syn_panel_first", "syn_panel_max"]},
        resolution_status={"syn_panel": "ambiguous"},
        declared_covariates=[_COV_COL, "syn_panel"],
    )
    study, _run_dir, payloads = _setup_study_and_run(
        tmp_path,
        monkeypatch,
        include_agent_plan=False,
        extra_study={
            "covariates": [_COV_COL, "syn_panel"],
            "covariate_rationales": {
                _COV_COL: "Baseline demographic confounder measured before admission.",
                "syn_panel": "Baseline lab confounder measured prior to landmark.",
            },
            "covariate_temporal_roles": {
                _COV_COL: "baseline_static",
                "syn_panel": "at_or_before_time_zero",
            },
            "covariate_operationalizations": {_COV_COL: _COV_COL},
            "execution_concepts": {
                "primary_exposure": _FIRST_COL,
                "outcome": _OUTCOME_COL,
                "covariates": [_COV_COL, "syn_panel"],
            },
        },
        quality_gate={
            "gate": {
                "status": "blocked",
                "reason": "web_covariate_operationalization_required",
                "detail": {
                    "missing_operationalizations": ["syn_panel"],
                    "field": "covariate_operationalizations",
                    "candidate_columns": {"syn_panel": ["syn_panel_first", "syn_panel_max"]},
                    "decision_code": card["decision_code"],
                    "decision_card": card,
                },
            }
        },
    )

    pending = plan_decisions.pending_covariate_operationalization_question(study, payloads)
    assert pending is not None
    assert pending["code"] == plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION

    ctx = _tool_context(
        study,
        run_id="run_u23_arrangement_01",
        user_message="",
    )
    result = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": plan_decisions.COVARIATE_OPERATIONALIZATION_DECISION,
            "option_id": "bind_column__syn_panel__syn_panel_first",
            "card_sha256": card["card_sha256"],
        },
        ctx,
    )
    assert result["status"] == "ok"
    assert result["code"] == "plan_decision_confirmed"
    updated = study_contexts.get_context(study["id"])
    assert updated is not None
    assert updated["covariate_operationalizations"]["syn_panel"] == "syn_panel_first"
    assert plan_decisions.pending_covariate_operationalization_question(updated, payloads) is None
