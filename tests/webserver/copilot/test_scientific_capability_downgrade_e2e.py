"""End-to-end web/copilot flow for SCIENTIFIC_CAPABILITY_NOT_REPORTABLE downgrade option.

Synthetic studies and plans only.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from easyicu.research_agent.authority.plan_review import (
    HumanReviewRequest,
    PlanReviewAuthority,
)
from easyicu.research_agent.canonical_json import canonical_sha256
from easyicu.research_agent.contracts.endpoint import EndpointSpec
from easyicu.research_agent.contracts.model_terms import ModelTermSpec
from easyicu.research_agent.orchestration.profiles import (
    CURRENT_WEB_E1_REVIEWED_DEMO_DEV_PROFILE_REF,
    get_submission_profile,
)
from easyicu.research_agent.orchestration.scientific_plan_review_gate import (
    SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID,
)
from easyicu.research_agent.planning.cohort_contract import CohortDefinition
from easyicu.research_agent.planning.design_selection import (
    ResearchDesignCandidate,
    ResearchDesignSelection,
)
from easyicu.research_agent.planning.scientific_review import (
    build_plan_scientific_review,
)
from easyicu.research_agent.schema import (
    AnalysisPlan,
    AnalysisStep,
    CohortDescriptor,
    ConceptDescriptor,
    MissingnessProfile,
    PlannedModelRequirement,
    ResearchContext,
    UserPreferences,
    VariableRole,
)
from easyicu.webserver import agent_pipeline_runs, study_contexts
from easyicu.webserver.agent_review_recovery import PendingReviewEntry
from easyicu.webserver.pi_copilot import (
    plan_decisions,
    service as service_module,
    tools,
    workflow as workflow_module,
)
from easyicu.webserver.pi_copilot.contracts import (
    AuthorityBinding,
    PiCopilotError,
    PiSessionRecord,
    ToolExecutionContext,
)
from easyicu.webserver.research_launch_runtime import (
    capability_downgrade_profile_overrides,
)


def _synthetic_context(
    *, confirmations: dict[str, bool] | None = None
) -> ResearchContext:
    constraints = {
        "cohort": {"exclude_readmissions": True},
        "confirmations": dict(
            confirmations
            or {"extraction_completed": True, "plan_robustness_analysis_only": True}
        ),
    }
    return ResearchContext(
        research_question=(
            "Estimate an interaction model between synth_marker and synth_cov_a "
            "for synth_event."
        ),
        cohort=CohortDescriptor(
            cohort_name="synthetic_u27_web_cohort",
            database="miiv",
            n_stays=120,
            n_patients=120,
            id_columns=["stay_id", "patient_id"],
            outcome_columns=["synth_event"],
        ),
        variables=[
            ConceptDescriptor(
                name="synth_marker",
                role=VariableRole.INTERVENTION,
                dtype="int64",
                is_ordinal=True,
                ordinal_levels=[0, 1, 2],
                observed_domain={"n_unique": 3, "is_binary": False, "levels": [0, 1, 2]},
                missingness=MissingnessProfile(n_total=120, n_missing=0, fraction_missing=0.0),
            ),
            ConceptDescriptor(
                name="synth_event",
                role=VariableRole.OUTCOME,
                dtype="int64",
                description="Synthetic binary in-hospital event.",
                analysis_window="whole_hospital_stay",
                observed_domain={"n_unique": 2, "is_binary": True, "levels": [0, 1]},
                missingness=MissingnessProfile(n_total=120, n_missing=0, fraction_missing=0.0),
            ),
            ConceptDescriptor(
                name="synth_cov_a",
                role=VariableRole.DEMOGRAPHIC,
                dtype="float64",
                observed_domain={"n_unique": 30, "min": 20.0, "max": 80.0},
                missingness=MissingnessProfile(n_total=120, n_missing=0, fraction_missing=0.0),
            ),
        ],
        primary_exposure="synth_marker",
        target_outcome="synth_event",
        endpoint=EndpointSpec(
            name="synth_event",
            kind="binary",
            absence_semantics="no_absent_rows",
            levels=[0, 1],
        ),
        user_preferences=UserPreferences(
            inferred_analysis_family="ordinal_dose_response",
            covariate_selection="exact",
            covariates=["synth_cov_a"],
            covariate_rationales={
                "synth_cov_a": "Baseline severity confounder recorded at ICU admission.",
            },
            covariate_temporal_roles={"synth_cov_a": "baseline_static"},
            data_constraints=json.dumps(constraints),
        ),
    )


def _freeform_plan(*, execution_tier: str = "article") -> AnalysisPlan:
    return AnalysisPlan(
        research_question=(
            "Estimate an interaction model between synth_marker and synth_cov_a "
            "for synth_event."
        ),
        analysis_type="ordinal_dose_response",
        cohort=CohortDefinition(name="primary", selection_mode="all_input_rows"),
        design_selection=ResearchDesignSelection(
            execution_tier=execution_tier,
            claim_ceiling="analysis_only",
            candidates=[
                ResearchDesignCandidate(
                    design_id="synthetic_ordinal_trend",
                    analysis_type="ordinal_dose_response",
                    estimand="Ordered trend of synth_marker for synth_event.",
                    time_zero="ICU admission",
                    observation_window="ICU stay",
                    primary_method="Adjusted ordered-exposure logistic regression",
                    required_variables=["synth_marker", "synth_event", "synth_cov_a"],
                    assumptions=["Baseline covariates precede exposure."],
                    novelty_positioning="Synthetic capability test.",
                    figure_role="Ordered trend plot.",
                    supports="Exploratory ordered trend estimate.",
                    cannot_prove="Causal effect.",
                    reviewable_plan=[
                        "One row per synthetic ICU stay.",
                        "Baseline ordinal synth_marker exposure.",
                        "In-stay binary synth_event outcome.",
                        "Ordered-exposure logistic model adjusted for synth_cov_a.",
                        "Complete-case disclosure.",
                        "Analysis-only scope.",
                    ],
                    disposition="selected",
                    decision_reason="Matches synthetic ordered exposure request.",
                ),
                ResearchDesignCandidate(
                    design_id="rejected_crude",
                    analysis_type="ordinal_dose_response",
                    estimand="Unadjusted comparison.",
                    time_zero="ICU admission",
                    observation_window="ICU stay",
                    primary_method="Unadjusted comparison",
                    required_variables=["synth_marker", "synth_event"],
                    assumptions=["No confounding."],
                    novelty_positioning="Comparator.",
                    figure_role="Crude contrast.",
                    supports="Crude summary.",
                    cannot_prove="Adjusted association.",
                    disposition="rejected",
                    decision_reason="Omits adjustment.",
                ),
            ],
        ),
        steps=[
            AnalysisStep(
                step_id="05_primary",
                planned_analysis_role="primary",
                intent="Fit the synthetic ordered-exposure model.",
                inputs=["synth_marker", "synth_event", "synth_cov_a"],
                expected_outputs=["table:adjusted_association_estimates"],
                method="adjusted_association_models",
                model_requirements=[
                    PlannedModelRequirement(
                        requirement_id="primary_ordinal",
                        outcome="synth_event",
                        outcome_type="binary",
                        method_family="statsmodels_logit_mle",
                        exposure_source="synth_marker",
                        exposure_levels=["0", "1", "2"],
                        exposure_reference_level="0",
                        primary_contrast_level="2",
                        analysis_role="primary",
                        analysis_set="source_aware",
                        covariates=["synth_cov_a"],
                        model_terms=[
                            ModelTermSpec(
                                name="synth_marker",
                                role="exposure",
                                coding="categorical",
                                levels=["0", "1", "2"],
                                reference_level="0",
                                transform="treatment_contrast",
                            ),
                            ModelTermSpec(
                                name="synth_cov_a",
                                role="covariate",
                                coding="continuous",
                                transform="identity",
                            ),
                        ],
                    )
                ],
            )
        ],
    )


def _create_study(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    monkeypatch.setenv("EASYICU_HOME", str(tmp_path))
    export_dir = tmp_path / "synthetic_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    return study_contexts.upsert_context(
        {
            "id": "study-u27-capability",
            "question": (
                "Estimate an interaction model between synth_marker and synth_cov_a "
                "for synth_event."
            ),
            "purpose": "Synthetic capability downgrade verification",
            "data_source": {
                "database": "miiv",
                "path": str(export_dir),
                "label": "Synthetic MIIV Export",
            },
            "cohort": {"exclude_readmissions": True},
            "outcome": "synth_event",
            "primary_exposure": "synth_marker",
            "analysis_design": {
                "analysis_family": "association_study",
                "analysis_unit": "icu_stay",
                "variance_estimator": "model_based",
            },
            "confirmations": {
                "extraction_completed": True,
                "plan_robustness_analysis_only": True,
            },
        },
        lifecycle_write=False,
    )


def _write_run_artifacts(
    run_dir: Path,
    *,
    context: ResearchContext,
    plan: AnalysisPlan,
    review_dict: dict[str, Any],
    study_digest: str,
    run_id: str,
) -> dict[str, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx_bytes = context.model_dump_json(indent=2).encode("utf-8")
    plan_bytes = plan.model_dump_json(indent=2).encode("utf-8")
    rev_bytes = json.dumps(review_dict, indent=2, sort_keys=True).encode("utf-8")
    (run_dir / "research_context.json").write_bytes(ctx_bytes)
    (run_dir / "agent_plan.json").write_bytes(plan_bytes)
    (run_dir / "scientific_plan_review.json").write_bytes(rev_bytes)
    (run_dir / "source_run_manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "status": "human_review_pending",
                "scientific_configuration_sha256": study_digest,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "research_context": hashlib.sha256(ctx_bytes).hexdigest(),
        "agent_plan": hashlib.sha256(plan_bytes).hexdigest(),
        "scientific_plan_review": hashlib.sha256(rev_bytes).hexdigest(),
    }


def _pending_entry(
    *,
    run_id: str,
    wrapper_dir: Path,
    study: dict[str, Any],
    plan: AnalysisPlan,
    review_dict: dict[str, Any],
    digests: dict[str, str],
) -> PendingReviewEntry:
    reason = (
        "operator_plan_approval_required"
        if review_dict.get("approval_allowed") is True
        else "plan_scientific_changes_required"
    )
    authority = PlanReviewAuthority.create(
        plan=plan,
        evidence_sha256={
            "research_context": digests["research_context"],
            SCIENTIFIC_PLAN_REVIEW_EVIDENCE_ID: digests["scientific_plan_review"],
        },
    )
    req = HumanReviewRequest.create(
        kind="protocol_claim" if review_dict.get("approval_allowed") is True else "scientific_stop",
        summary="Review the scientific plan before execution.",
        authority_sha256=canonical_sha256(authority.model_dump(mode="json")),
        payload={
            "reason": reason,
            "approval_allowed": bool(review_dict.get("approval_allowed")),
            "plan_review_authority": authority.model_dump(mode="json"),
        },
    )
    pending = SimpleNamespace(
        run_id=run_id,
        run_dir=str(wrapper_dir),
        requests=[req],
        plan=plan,
    )
    return PendingReviewEntry(
        pipeline=SimpleNamespace(_config=SimpleNamespace(runner_kind="fake_runner")),
        pending=pending,
        wrapper_dir=wrapper_dir,
        study=dict(study),
        provider={},
        acquisition=None,
        created_at=1_700_000_000.0,
        budget_mode="full_reviewed",
        prepared_package_binding={"export_sha256": "e" * 64},
    )


def _review_payload_for_workflow(
    *,
    wrapper_dir: Path,
    plan: AnalysisPlan,
    review_dict: dict[str, Any],
    run_id: str,
) -> dict[str, Any]:
    return {
        "project_dir": str(wrapper_dir),
        "artifact_payloads": {
            "agent_plan.json": plan.model_dump(mode="json"),
            "scientific_plan_review.json": review_dict,
            "source_run_manifest.json": {
                "run_id": run_id,
                "status": "human_review_pending",
            },
        },
    }


def _service_with_session(
    monkeypatch: pytest.MonkeyPatch,
    *,
    session_id: str,
    study: dict[str, Any],
    run_row: dict[str, Any],
    plan: AnalysisPlan,
    review_dict: dict[str, Any],
) -> service_module.PiCopilotService:
    service = service_module.PiCopilotService.__new__(service_module.PiCopilotService)
    record = PiSessionRecord(
        session_id=session_id,
        project_id=str(study["id"]),
        binding=AuthorityBinding(
            study_context_id=str(study["id"]),
            study_revision=int(study["revision"]),
            run_id=str(run_row["run_id"]),
        ),
    )
    monkeypatch.setattr(service, "_scoped_record", lambda *a, **kw: record)
    monkeypatch.setattr(service, "_stale_details", lambda *a: {})
    monkeypatch.setattr(service, "_save_record", lambda *a: None)
    monkeypatch.setattr(
        service,
        "_binding_for_context",
        lambda updated, run_id=None: AuthorityBinding(
            study_context_id=str(updated["id"]),
            study_revision=int(updated["revision"]),
            run_id=run_id,
        ),
    )
    monkeypatch.setattr(
        service_module,
        "list_bound_run_history",
        lambda **kw: [dict(run_row)],
    )
    monkeypatch.setattr(
        service_module.agent_runs,
        "read_run_review",
        lambda project_dir: {
            "project_dir": project_dir,
            "artifact_payloads": {
                "agent_plan.json": plan.model_dump(mode="json"),
                "scientific_plan_review.json": review_dict,
                "source_run_manifest.json": {
                    "run_id": run_row["run_id"],
                    "status": "human_review_pending",
                },
            },
        },
    )
    return service


def test_capability_downgrade_end_to_end_card_and_tier_switch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    study = _create_study(monkeypatch, tmp_path)
    study_digest = study_contexts.scientific_configuration_sha256(study)
    context = _synthetic_context()
    plan = _freeform_plan(execution_tier="article")
    review = build_plan_scientific_review(
        context=context, plan=plan, require_reportable_capability=True
    )
    review_dict = review.model_dump(mode="json")
    assert review.approval_allowed is False
    assert any(
        f.code == "SCIENTIFIC_CAPABILITY_NOT_REPORTABLE" and f.severity == "blocker"
        for f in review.findings
    )

    run_id = "run_u27_cap_01"
    wrapper_dir = tmp_path / "runs" / run_id
    digests = _write_run_artifacts(
        wrapper_dir,
        context=context,
        plan=plan,
        review_dict=review_dict,
        study_digest=study_digest,
        run_id=run_id,
    )
    entry = _pending_entry(
        run_id=run_id,
        wrapper_dir=wrapper_dir,
        study=study,
        plan=plan,
        review_dict=review_dict,
        digests=digests,
    )
    assert (
        agent_pipeline_runs._pending_plan_approval_allowed(
            run_dir=wrapper_dir,
            pending=entry.pending,
            plan_recommendation_complete=True,
            population_acceptance=None,
        )
        is False
    )

    run_row = {
        "run_id": run_id,
        "run_type": "full",
        "engine": "easyicu.research_agent.pipeline",
        "gate_status": "blocked",
        "run_status": "human_review_pending",
        "project_dir": str(wrapper_dir),
        "scientific_configuration_sha256": study_digest,
        "pending_review_reason_codes": ["plan_scientific_changes_required"],
        "plan_approval_allowed": False,
        "artifact_names": [
            "agent_plan.json",
            "scientific_plan_review.json",
            "research_context.json",
            "source_run_manifest.json",
        ],
    }
    review_payload = _review_payload_for_workflow(
        wrapper_dir=wrapper_dir,
        plan=plan,
        review_dict=review_dict,
        run_id=run_id,
    )
    snapshot = workflow_module.build_research_workflow_snapshot(
        study=study,
        active_export_present=True,
        active_job=None,
        latest_run=run_row,
        plan_review_authority={
            **run_row,
            "resumable_here": True,
            "scientific_plan_review": review_dict,
        },
    )
    enriched = workflow_module._enrich_plan_review(
        snapshot, study=study, review=review_payload, run=run_row
    )
    assert enriched.next_action_code == "plan_scientific_changes_required"
    questions = (enriched.plan_review_summary or {}).get("authorization_questions") or []
    cap_q = next(
        q for q in questions if q.get("code") == "SCIENTIFIC_CAPABILITY_NOT_REPORTABLE"
    )
    options = (cap_q.get("decision_context") or {}).get("options") or []
    opt_by_id = {opt["option_id"]: opt for opt in options}
    assert set(opt_by_id) == {
        "downgrade_to_analysis_results_only",
        "regenerate_with_registered_capability",
    }
    downgrade_opt = opt_by_id["downgrade_to_analysis_results_only"]
    assert downgrade_opt["kind"] == "decision"
    assert downgrade_opt["label_en"] == "Downgrade to analysis results only"
    assert downgrade_opt["label_zh"] == "降级为只要分析结果"
    assert downgrade_opt["target_execution_tier"] == "first_result"
    assert opt_by_id["regenerate_with_registered_capability"]["kind"] == "prefill"

    # Without the typed decision, approval is refused.
    monkeypatch.setattr(
        agent_pipeline_runs._PENDING_REVIEWS,
        "get",
        lambda key: entry if key == run_id else None,
    )
    monkeypatch.setattr(
        agent_pipeline_runs.dataio,
        "validate_research_pipeline_source",
        lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        agent_pipeline_runs.run_patient_grouping,
        "require_patient_groups_for_approval",
        lambda *a, **kw: None,
    )
    with pytest.raises(agent_pipeline_runs.ResearchPipelineRunError) as refused:
        agent_pipeline_runs.resume_research_pipeline(
            run_id=run_id,
            study_context_id=study["id"],
            decision="approved",
            reviewer="synthetic_reviewer",
            note="",
            job=SimpleNamespace(id="job-refuse", emit=lambda *a, **kw: None),
            current_study_context=study,
        )
    assert refused.value.code == "scientific_plan_review_changes_required"

    # Service confirms the downgrade decision (and refuses prefill/unknown ids).
    service = _service_with_session(
        monkeypatch,
        session_id="sess-u27-card",
        study=study,
        run_row=run_row,
        plan=plan,
        review_dict=review_dict,
    )
    with pytest.raises(PiCopilotError) as bad_opt:
        service.confirm_plan_decision(
            "sess-u27-card",
            project_id=str(study["id"]),
            decision_code="SCIENTIFIC_CAPABILITY_NOT_REPORTABLE",
            option_id="regenerate_with_registered_capability",
            expected_revision=int(study["revision"]),
            run_id=run_id,
        )
    assert bad_opt.value.code == "plan_decision_option_unknown"

    receipt = service.confirm_plan_decision(
        "sess-u27-card",
        project_id=str(study["id"]),
        decision_code="SCIENTIFIC_CAPABILITY_NOT_REPORTABLE",
        option_id="downgrade_to_analysis_results_only",
        expected_revision=int(study["revision"]),
        run_id=run_id,
    )
    assert receipt["ok"] is True
    assert receipt["code"] == "plan_decision_confirmed"
    assert receipt["next_action"] == "replan"

    updated_study = study_contexts.get_context(study["id"])
    assert updated_study is not None
    assert updated_study["confirmations"]["plan_capability_analysis_only"] is True
    assert plan_decisions.decision_is_resolved(
        updated_study, "SCIENTIFIC_CAPABILITY_NOT_REPORTABLE"
    )
    assert plan_decisions.pending_authorization_questions(updated_study, questions) == []

    # Launch tier switches to first_result / analysis-only for the downgraded study.
    web_profile = get_submission_profile(CURRENT_WEB_E1_REVIEWED_DEMO_DEV_PROFILE_REF)
    overrides = capability_downgrade_profile_overrides(updated_study, web_profile)
    assert overrides == {
        "execution_tier": "first_result",
        "generate_manuscript": False,
        "enable_latex": False,
    }

    # Next review with the updated StudyContext passes as analysis_only and allows approval.
    next_context = _synthetic_context(confirmations=updated_study["confirmations"])
    next_plan = _freeform_plan(execution_tier=overrides["execution_tier"])
    next_review = build_plan_scientific_review(
        context=next_context,
        plan=next_plan,
        require_reportable_capability=True,
    )
    assert next_review.approval_allowed is True
    assert next_review.status == "analysis_only"
    assert next_review.top_journal_candidate is False
    assert "SCIENTIFIC_CAPABILITY_NOT_REPORTABLE" not in {
        f.code for f in next_review.findings
    }
    assert "SCIENTIFIC_CAPABILITY_DOWNGRADED_TO_ANALYSIS_ONLY" in {
        f.code for f in next_review.findings
    }

    next_run_id = "run_u27_cap_02"
    next_wrapper = tmp_path / "runs" / next_run_id
    next_digest = study_contexts.scientific_configuration_sha256(updated_study)
    next_review_dict = next_review.model_dump(mode="json")
    next_digests = _write_run_artifacts(
        next_wrapper,
        context=next_context,
        plan=next_plan,
        review_dict=next_review_dict,
        study_digest=next_digest,
        run_id=next_run_id,
    )
    next_entry = _pending_entry(
        run_id=next_run_id,
        wrapper_dir=next_wrapper,
        study=updated_study,
        plan=next_plan,
        review_dict=next_review_dict,
        digests=next_digests,
    )
    assert (
        agent_pipeline_runs._pending_plan_approval_allowed(
            run_dir=next_wrapper,
            pending=next_entry.pending,
            plan_recommendation_complete=True,
            population_acceptance=None,
        )
        is True
    )

    next_run_row = {
        "run_id": next_run_id,
        "run_type": "full",
        "engine": "easyicu.research_agent.pipeline",
        "gate_status": "blocked",
        "run_status": "human_review_pending",
        "project_dir": str(next_wrapper),
        "scientific_configuration_sha256": next_digest,
        "pending_review_reason_codes": ["operator_plan_approval_required"],
        "plan_approval_allowed": True,
        "artifact_names": [
            "agent_plan.json",
            "scientific_plan_review.json",
            "research_context.json",
            "source_run_manifest.json",
        ],
    }
    next_snapshot = workflow_module.build_research_workflow_snapshot(
        study=updated_study,
        active_export_present=True,
        active_job=None,
        latest_run=next_run_row,
        plan_review_authority={
            **next_run_row,
            "resumable_here": True,
            "scientific_plan_review": next_review_dict,
        },
    )
    assert next_snapshot.next_action_code == "operator_plan_approval_required"
    assert next_snapshot.plan_execution_ready is True
    assert next_plan.design_selection.execution_tier == "first_result"


def test_chat_tool_records_capability_downgrade_decision_via_same_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    study = _create_study(monkeypatch, tmp_path)
    study_digest = study_contexts.scientific_configuration_sha256(study)
    context = _synthetic_context()
    plan = _freeform_plan(execution_tier="article")
    review = build_plan_scientific_review(
        context=context, plan=plan, require_reportable_capability=True
    )
    review_dict = review.model_dump(mode="json")
    run_id = "run_u27_chat_01"
    wrapper_dir = tmp_path / "runs" / run_id
    _write_run_artifacts(
        wrapper_dir,
        context=context,
        plan=plan,
        review_dict=review_dict,
        study_digest=study_digest,
        run_id=run_id,
    )
    run_row = {
        "run_id": run_id,
        "project_dir": str(wrapper_dir),
        "scientific_configuration_sha256": study_digest,
    }
    service = _service_with_session(
        monkeypatch,
        session_id="sess-u27-chat",
        study=study,
        run_row=run_row,
        plan=plan,
        review_dict=review_dict,
    )
    session = PiSessionRecord(
        session_id="sess-u27-chat",
        project_id=str(study["id"]),
        binding=AuthorityBinding(
            study_context_id=str(study["id"]),
            study_revision=int(study["revision"]),
            run_id=run_id,
        ),
    )

    # Without configure grant, chat tool is blocked.
    denied_ctx = ToolExecutionContext(
        session=session.model_copy(deep=True),
        user_message="Downgrade to analysis results only",
        allowed_actions=(),
        confirm_plan_decision=lambda **kw: service.confirm_plan_decision(
            session.session_id,
            project_id=session.project_id,
            expected_revision=int(session.binding.study_revision or 0),
            run_id=str(session.binding.run_id or ""),
            **kw,
        ),
    )
    denied = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": "SCIENTIFIC_CAPABILITY_NOT_REPORTABLE",
            "option_id": "downgrade_to_analysis_results_only",
        },
        denied_ctx,
    )
    assert denied["status"] == "blocked"
    assert denied["code"] == "pi_action_authorization_required"
    assert (
        study_contexts.get_context(study["id"])["confirmations"].get(
            "plan_capability_analysis_only"
        )
        is not True
    )

    # With configure grant, chat tool records the exact typed decision.
    tool_ctx = ToolExecutionContext(
        session=session.model_copy(deep=True),
        user_message="降级为只要分析结果",
        allowed_actions=("configure",),
        confirm_plan_decision=lambda **kw: service.confirm_plan_decision(
            session.session_id,
            project_id=session.project_id,
            expected_revision=int(session.binding.study_revision or 0),
            run_id=str(session.binding.run_id or ""),
            **kw,
        ),
    )
    result = tools.execute_tool(
        "easyicu_confirm_plan_decision",
        {
            "decision_code": "SCIENTIFIC_CAPABILITY_NOT_REPORTABLE",
            "option_id": "downgrade_to_analysis_results_only",
        },
        tool_ctx,
    )
    assert result["status"] == "ok"
    assert result["code"] == "plan_decision_confirmed"
    assert result["details"]["rebind_required"] is True
    assert result["details"]["host_rebind_after_turn"] is True
    updated = study_contexts.get_context(study["id"])
    assert updated is not None
    assert updated["confirmations"]["plan_capability_analysis_only"] is True
    assert plan_decisions.decision_is_resolved(
        updated, "SCIENTIFIC_CAPABILITY_NOT_REPORTABLE"
    )
